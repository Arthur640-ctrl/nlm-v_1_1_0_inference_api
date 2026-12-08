import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from contextlib import asynccontextmanager
from inference_motor.services import load_model, generate
from inference_motor.knn_v_1_1_0 import Sequence

from config import load_config

from routers import completion

config = load_config()
api_cfg = config.get("api", {})
cors_cfg = api_cfg.get("cors", {})

import asyncio
import httpx
from inference_motor.services import _is_laoded


async def node_reporter_loop(config: dict):
    model_id : str = config.get("model_id", "nlm/v_0_0_0")
    node_id : str = config.get("node_id", "node_xxx")

    master_api : dict = config.get("master_api", {})
    master_url : str = master_api.get("url", "https://dev.api.tyrelai.gleeze.com")
    token : str = master_api.get("token", "token")
    interval : int = master_api.get("heartbeats_period_sec", 15)
    
    if not (node_id and token and master_url):
        print("[NODE] Config master absente : heartbeat désactivé.")
        return

    headers = {"Authorization": f"Bearer {token}"}

    async with httpx.AsyncClient(timeout=5.0) as client:
        # 1. Authentification initiale auprès de l'API master
        while True:
            try:
                resp = await client.post(
                    f"{master_url}/nodes/auth",
                    json={"node_id": node_id, "token": token},
                    headers=headers,
                )
                if resp.status_code == 200:
                    print(f"[NODE] Authentifié auprès du master ({node_id})")
                    break
                print(f"[NODE] Échec auth master ({resp.status_code}) : {resp.text}")
            except Exception as exc:
                print(f"[NODE] Master injoignable pour auth : {exc}")
            await asyncio.sleep(5)

        # 2. Boucle de heartbeat périodique
        while True:
            await asyncio.sleep(interval)
            try:
                payload = {
                    "node_id": node_id,
                    "model_id": model_id,
                    "model_loaded": _is_laoded(),
                    "metrics": {},
                }
                resp = await client.post(
                    f"{master_url}/nodes/heartbeat",
                    json=payload,
                    headers=headers,
                )
                if resp.status_code in (401, 403):
                    print("[NODE] Token rejeté par le master, re-authentification...")
                    await client.post(
                        f"{master_url}/nodes/auth",
                        json={"node_id": node_id, "token": token},
                        headers=headers,
                    )
            except Exception as exc:
                print(f"[NODE] Erreur heartbeat : {exc}")

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("[API] - Starting...")

    print("[MOTOR] - Loading model...")

    model_loading_result : bool = load_model(config=config)

    print("[MOTOR] - Model Loaded !")


    print("[API] - Started")

    reporter_task = asyncio.create_task(node_reporter_loop(config))

    yield

    print("[API] - Stopping...")

    reporter_task.cancel()

    print("[API] - Stopped !")

    

app = FastAPI(title=api_cfg.get("title", "TyrelAI - Inference node"), lifespan=lifespan)


@app.middleware("http")
async def custom_forward_middleware(request: Request, call_next):
    response = await call_next(request)
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_cfg.get("allow_origins", []),
    allow_credentials=cors_cfg.get("allow_credentials", True),
    allow_methods=cors_cfg.get("allow_methods", ["*"]),
    allow_headers=cors_cfg.get("allow_headers", ["*"]),
)


@app.get("/")
def read_root():
    return {
        "status": "ok",
        "message": api_cfg.get("title", "TyrelAI - Inference node"),
        "model_id": config.get("model_id"),
    }


app.include_router(completion.router)

if __name__ == "__main__":
    host = api_cfg.get("host", "0.0.0.0")
    port = api_cfg.get("port", "8000")
    verbose = bool(config.get("debug", {}).get("verbose", False))

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=False,
        log_level="debug" if verbose else "info",
    )