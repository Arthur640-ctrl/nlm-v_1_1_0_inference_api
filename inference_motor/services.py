from inference_motor.knn_v_1_1_0 import SeqModel
from inference_motor.model_v_1_1_0 import Model
import math
import torch
import time

nlm_model : Model = None
seq_model : SeqModel = None

def _is_laoded() -> bool:
    """
    Return if the model is loaded or not

    Returns:
        bool
    """

    return nlm_model != None and seq_model != None

def load_model(config : dict = {}) -> bool:
    global nlm_model, seq_model
    
    if _is_laoded():
        return True

    # Nlm model
    nlm_config : dict = config.get("nlm_model_config", {})
    nlm_hyperparameters : dict = nlm_config.get("hyperparameters", {})

    nlm_model = Model(
        tokenizer_path=nlm_hyperparameters.get("tokenizer_path", "tokenizer.json"),
        embedding_dim=nlm_hyperparameters.get("embedding_dim", 512),
        number_context=nlm_hyperparameters.get("number_context", 24),
        context_vector_dim=nlm_hyperparameters.get("number_context", 256),
        context_nn_hidden_dim=nlm_hyperparameters.get("context_nn_hidden_dim", 1024),
        context_length=nlm_hyperparameters.get("context_length"),
        decoder_hidden_dims=nlm_hyperparameters.get("decoder_hidden_dims", [4096, 2048, 1024]),

        device=nlm_config.get("device", "cpu")
    )

    nlm_model.load(path=nlm_config.get("nlm_model_checkpoint", "checkpoint.pth"))

    # knn model
    seq_config : dict = config.get("seq_model_config", {})
    seq_hyperparameters : dict = nlm_config.get("hyperparameters", {})

    seq_model = SeqModel(
        ctx_length=seq_hyperparameters.get("context_length", 256),
        model=nlm_model
    )

    seq_model.load_sequences(file_path=seq_config.get("sequences_path", "sequences.pt"))

    return True

def generate(
    prompt: str,

    # Config
    config : dict = {},

    # SeqModel options
    seq_model_enable : bool = False,

    # End generation
    eos_token_enable: bool = True,
    eos_token: str = "</assistant>",

    max_output_token: int = 256,

    # Topk
    nlm_topk : int = 200,
    output_topk: int = 10,

    # Temperature
    nlm_temperature : float = 0.3,
    output_temperature : float = 0.3,

    # EPS
    eps_seq : float = 1e-6,
    eps_nlm: float = 1e-6,
) -> dict:

    if not _is_laoded():
        return {"result": "Model not loaded"}

    encoded_prompt : list[int] = nlm_model.tokenizer.encode(prompt.lower())
    prompt_len : int = len(encoded_prompt) 
    
    encoded_eos : list[int] = nlm_model.tokenizer.encode(eos_token.lower())
    eos_len : int = len(encoded_eos)

    stopped_by_eos : bool = False

    start_time = time.perf_counter()

    seq_inf_config : dict = config.get("seq_model_config", {}).get("inference", {})

    while True:

        if len(encoded_prompt) - prompt_len == max_output_token:
            break

        if eos_token_enable and eos_len > 0 and len(encoded_prompt) >= eos_len and encoded_prompt[-eos_len:] == encoded_eos:
            stopped_by_eos = True
            break

        if seq_model_enable:
            seq_probs: list[tuple[int, dict]] = seq_model.generate(
                prompt=encoded_prompt,
                num_batches=seq_inf_config.get("num_batches", 5),
                batch_size=seq_inf_config.get("batch_size", 500),
                top_n=seq_inf_config.get("top_n", 40),
                threshold=seq_inf_config.get("threshold", 0.25),
                w_sem=seq_inf_config.get("w_sem", 0.30),
                w_lex=seq_inf_config.get("w_lex", 0.25),
                w_suf=seq_inf_config.get("w_suf", 0.45),
                suffix_n=seq_inf_config.get("suffix_n", 8),
                rank_alpha=seq_inf_config.get("rank_alpha", 2.0),
                rank_k=seq_inf_config.get("rank_k", 10.0),
                min_max=seq_inf_config.get("min_max", 0.7),
                verbose=bool(seq_inf_config.get("verbose", False)),
            )
            nlm_probs : dict = nlm_model.get_probs(user_input=encoded_prompt, topk=nlm_topk, temperature=nlm_temperature)

            seq_probs = {tok: info["final"] for tok, info in seq_probs}
            nlm_probs = {t["token_id"]: t["prob"] for t in nlm_probs["topk"]}

            union = set(seq_probs) | set(nlm_probs)
            fused = {}
            for tok in union:
                p_knn = seq_probs.get(tok, 0.0)
                p_model = nlm_probs.get(tok, eps_nlm)

                log_score = math.log(p_model + eps_nlm) + 0.5 * math.log(p_knn + eps_seq)
                fused[tok] = {"knn": p_knn, "model": p_model, "log_score": log_score}

            # Softmax final
            log_t = torch.tensor([v["log_score"] for v in fused.values()])
            probs = torch.softmax(log_t, dim=-1).tolist()
            for tok, p in zip(fused.keys(), probs):
                fused[tok]["prob"] = p

            ranked_fused = sorted(fused.items(), key=lambda kv: kv[1]["prob"], reverse=True)

            topk = ranked_fused[:output_topk]

            if output_temperature <= 0:
                next_token = topk[0][0]
            else:
                scaled_logits = torch.tensor(
                    [info["log_score"] / output_temperature for _, info in topk],
                    dtype=torch.float32,
                )
                sample_probs = torch.softmax(scaled_logits, dim=-1)
                idx = torch.multinomial(sample_probs, num_samples=1).item()
                next_token = topk[idx][0]

            encoded_prompt.append(next_token)
        else:
            nlm_output : dict = nlm_model.generate(
                user_input=encoded_prompt,
                steps=1,
                temperature=output_temperature,
                topk=output_topk
            )

            encoded_prompt.append(nlm_output["output_tokens_encoded"][0])

    output_tokens = encoded_prompt[prompt_len:]

    elapsed_s = max(time.perf_counter() - start_time, 1e-9)
    tokens_generated = len(output_tokens)
    tokens_per_sec = tokens_generated / elapsed_s

    if stopped_by_eos and eos_len > 0:
        output_tokens = output_tokens[:-eos_len]

    decoded_text = nlm_model.tokenizer.decode(output_tokens).strip()

    return {
        "result": decoded_text,
        "metrics": {
            "tokens_generated": tokens_generated,
            "elapsed_seconds": round(elapsed_s, 4),
            "tokens_per_second": round(tokens_per_sec, 2),
            "stop_reason": "eos" if stopped_by_eos else "max_tokens",
        },
    }
