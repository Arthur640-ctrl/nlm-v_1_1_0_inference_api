import torch
import torch.nn as nn
import re
import matplotlib.pyplot as plt
import json
from pathlib import Path
from inference_motor.tokenizer_v_1_1_0 import BPETokenizer
import random
import time
import threading

class Model(nn.Module):
    def __init__(
        self,
        # Hyperparms
        tokenizer_path: str = "tokenizer.json",
        embedding_dim: int = 128,
        number_context: int = 4,
        context_vector_dim: int = 128,
        context_length: int = 56,
        context_nn_hidden_dim: int = 128,

        # Gen
        topk: int = 10,
        temperature: float = 0.8,

        # Train
        epochs: int = 100,
        batch_size: int = 8,
        train_prompt = "Les scientifiques ont découvert que",
        lr: float = 3e-4,
        weight_decay: float = 0.01,

        # Decoder
        decoder_hidden_dims: list[int] = None,
        decoder_dropout: float = 0.0,

        # Utils
        device: str = "cuda"
    ):  
        super().__init__()

        self.tokenizer = BPETokenizer()
        self.tokenizer.load(tokenizer_path)

        self.tokenizer_path = tokenizer_path

        self.embedding_dim = embedding_dim
        self.context_vectors_dim = context_vector_dim
        self.context_length = context_length
        self.context_nn_hidden_dim = context_nn_hidden_dim
        self.number_context = number_context

        self.topk = topk
        self.temperature = temperature
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_prompt = train_prompt

        self.vocab_size = self.tokenizer.vocab_size

        self.lr = lr
        self.weight_decay = weight_decay

        self.decoder_hidden_dims = decoder_hidden_dims
        self.decoder_dropout = decoder_dropout

        self.device = torch.device(device)

        self.history = {}
        self.train_stats = {}
        self._checkpoint_requested = threading.Event()

        self.model_base_path = ""

        # Création du modèle
        self.create_model()

    def request_checkpoint(self) -> None:
        self._checkpoint_requested.set()

    class ContextNN(nn.Module):
        def __init__(
            self, 
            embedding_dim: int = 128,
            context_dim: int = 128,
            num_contexts: int = 4,
            hidden_dim: int = 128
        ):
            super().__init__()

            self.embedding_dim = embedding_dim
            self.context_dim = context_dim
            self.num_contexts = num_contexts

            input_dim = self.embedding_dim + self.num_contexts * self.context_dim

            self.norm = nn.LayerNorm(self.context_dim)

            # Modele commun
            self.shared_model = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(p=0.1)
            )

            # Tetes de génération des deltas et des gamma
            self.delta_head = nn.Linear(hidden_dim, num_contexts * context_dim)
            self.gamma_head = nn.Linear(hidden_dim, num_contexts * context_dim)

        def forward(self, token_embedding, context_vectors):
            # Aplatir les vecteurs en conservant la dimension du batch
            context_flat = context_vectors.reshape(
                context_vectors.size(0),
                -1
            )

            # Fusionner l'embedding du token et les n vecteurs de context dans un seul tensor pour pouvoir le mettre dans le reseau de neuronne
            x = torch.cat([token_embedding, context_flat], dim=1)

            # Avoir le resultat du modele partagé 
            shared_output = self.shared_model(x)

            # Delta :
            delta = self.delta_head(shared_output)
            delta = delta.view(
                context_vectors.size(0),
                self.num_contexts,
                self.context_dim
            )

            delta = self.norm(delta)

            # Gamma 
            gamma = self.gamma_head(shared_output)

            gamma = gamma.view(
                context_vectors.size(0),
                self.num_contexts,
                self.context_dim
            )

            gamma = torch.sigmoid(gamma)

            return delta, gamma

    def build_decoder(self):
        layers = []
        # Dimension d'entrée : nombre de contextes * leur taille
        in_dim = self.number_context * self.context_vectors_dim

        # On boucle sur les dimensions cachées
        for h_dim in self.decoder_hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            
            # Ajout d'une normalisation pour éviter que les gradients ne dérivent
            layers.append(nn.LayerNorm(h_dim)) 
            
            layers.append(nn.GELU())
            
            if self.decoder_dropout > 0:
                layers.append(nn.Dropout(self.decoder_dropout))
            
            in_dim = h_dim
        
        # Couche finale vers le vocabulaire
        layers.append(nn.Linear(in_dim, self.vocab_size))

        return nn.Sequential(*layers)

    def create_model(self):
        # creation des vecteurs de context
        self.context_vectors = torch.zeros(
            self.number_context,
            self.context_vectors_dim,
            device=self.device
        )

        # embeddings
        self.embeddings = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim
        ).to(self.device)

        # context nn
        self.context_model_nn = self.ContextNN(
            embedding_dim=self.embedding_dim,
            context_dim=self.context_vectors_dim,
            num_contexts=self.number_context,
            hidden_dim=self.context_nn_hidden_dim
        ).to(self.device)

        # couche de normalisation
        self.context_norm = nn.LayerNorm(
            self.context_vectors_dim
        ).to(self.device)

        # decoder
        if self.decoder_hidden_dims is None:
            self.decoder_hidden_dims = [4096, 4096]

        self.decoder = self.build_decoder().to(self.device)

        # optimizer
        self.optimizer = torch.optim.AdamW(
            list(self.context_model_nn.parameters()) +
            list(self.embeddings.parameters()) +
            list(self.decoder.parameters()) +
            list(self.context_norm.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        # scaler
        self.scaler = torch.amp.GradScaler(self.device)

        # scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )

    @torch.no_grad()
    def get_probs(
        self,
        user_input: list[int],
        topk: int = 40,
        temperature: float = None,
        return_full: bool = False,
    ):
        """
        Retourne les statistiques de prédiction du prochain token après `user_input`.

        Contrairement à generate(), NE renormalise PAS sur top-k.
        Les probas retournées sont les vraies softmax sur tout le vocab.

        Args:
            user_input : texte du prompt tokenizé
            topk : nb de tokens à retourner dans le topk
            temperature : si None, utilise self.temperature
            return_full : si True, retourne aussi la distribution complète [vocab_size]

        Returns:
            {
                "topk": [{"token_id", "token_str", "prob"}, ...],  # vraies probas
                "max_prob": float,
                "entropy": float,
                "perplexity": float,
                "top1": {"token_id", "token_str", "prob"},
                "full_probs": torch.Tensor | None,   # si return_full=True
            }
        """
        if temperature is None:
            temperature = self.temperature

        # --- 1. Reconstruire le contexte (même logique que generate) ---
        self.context_vectors = torch.zeros(
            1, self.number_context, self.context_vectors_dim, device=self.device
        )

        self.context_model_nn.eval()   # ← IMPORTANT : désactive dropout
        self.context_norm.eval()

        for token in user_input:
            token_tensor = torch.tensor([token], device=self.device, dtype=torch.long)
            token_embed = self.embeddings(token_tensor)

            deltas, gamma = self.context_model_nn(token_embed, self.context_vectors)
            self.context_vectors = gamma * self.context_vectors + (1.0 - gamma) * deltas
            self.context_vectors = self.context_norm(self.context_vectors)

        # --- 2. Forward ---
        context = self.context_vectors.reshape(1, -1)
        logits = self.decoder(context)   # [1, vocab_size]

        # --- 3. VRAIES probas : softmax SANS renormalisation top-k ---
        probs = torch.softmax(logits / temperature, dim=-1)[0]   # [vocab_size]

        # --- 4. Top-k avec vraies probas ---
        top_probs, top_ids = probs.topk(topk)

        topk_list = [
            {
                "token_id": int(idx),
                "token_str": self.tokenizer.decode([int(idx)]),
                "prob": float(p),
            }
            for idx, p in zip(top_ids, top_probs)
        ]

        # --- 5. Stats ---
        entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
        max_prob = topk_list[0]["prob"]

        result = {
            "topk": topk_list,
            "max_prob": max_prob,
            "entropy": entropy,
            "perplexity": float(torch.exp(torch.tensor(entropy))),
            "top1": topk_list[0],
            "full_probs": probs.cpu() if return_full else None,
        }

        return result

    @torch.no_grad()
    def generate(
        self,
        user_input: list[int],
        steps: int = 1,
        temperature: float = None,
        topk: int = 10
    ):
        # Utiliser les paramètres du modèle par défaut
        if temperature is None:
            temperature = self.temperature

        if topk is None:
            topk = self.topk

        self.context_vectors = torch.zeros(
            1,
            self.number_context,
            self.context_vectors_dim,
            device=self.device
        )

        # Tokens générés
        generated = user_input.copy()
        new_tokens = []

        for token in generated:

            token_tensor = torch.tensor(
                [token],
                device=self.device,
                dtype=torch.long
            )

            token_embed = self.embeddings(
                token_tensor
            )

            deltas, gamma = self.context_model_nn(
                token_embed,
                self.context_vectors
            )

            self.context_vectors = (
                gamma * self.context_vectors
                + (1.0 - gamma) * deltas
            )

            # Normalisation du contexte
            self.context_vectors = self.context_norm(
                self.context_vectors
            )

        topk_history = []

        for step in range(steps):

            context = self.context_vectors.reshape(
                1,
                -1
            )

            # Shape logits :
            # [1, vocab_size]
            logits = self.decoder(
                context
            )

            probs = torch.softmax(
                logits / temperature,
                dim=-1
            )

            values, indices = torch.topk(
                probs,
                topk,
                dim=-1
            )

            # Renormalisation des probabilités du Top-K
            values = values / values.sum(
                dim=-1,
                keepdim=True
            )

            step_topk = [
                {
                    "token_id": idx.item(),
                    "token_str": self.tokenizer.decode([idx.item()]),
                    "score": val.item()
                }
                for idx, val in zip(indices[0], values[0])
            ]
            topk_history.append(step_topk)



            sampled_index = torch.multinomial(
                values,
                num_samples=1
            )

            next_token = indices[
                0,
                sampled_index.item()
            ].item()

            # Sauvegarder le token
            generated.append(
                next_token
            )

            new_tokens.append(
                next_token
            )

            token_tensor = torch.tensor(
                [next_token],
                device=self.device,
                dtype=torch.long
            )

            token_embed = self.embeddings(
                token_tensor
            )

            deltas, gamma = self.context_model_nn(
                token_embed,
                self.context_vectors
            )

            self.context_vectors = (
                gamma * self.context_vectors
                + (1.0 - gamma) * deltas
            )

            self.context_vectors = self.context_norm(
                self.context_vectors
            )

        return {
            "user_input_decoded": user_input,
            "user_input_encoded": user_input,

            "output_tokens_encoded": new_tokens,
            "output_tokens_decoded": self.tokenizer.decode(
                new_tokens
            ),

            "topk": topk_history
        }
    
    def train_model(
        self, 
        corpus_folder: str = "",
        epochs: int = None,  
        batch_size: int = None,
        save_path: str = "train_checkpoint",
        excluded_files: list[str] = [],
        resume_step: int = 0
    ):
        if epochs is None:
            epochs = self.epochs

        if batch_size is None:
            batch_size = self.batch_size

        start_epoch = 0
        if self.history:
            last_epochs = [int(e) for e in self.history.keys()]
            if last_epochs:
                start_epoch = max(last_epochs) + 1
                print(f"Resuming training at epoch {start_epoch}")  

        global_step = 0
        if resume_step > 0:
            print(f"Reprise exacte de l'entraînement ciblé au step {resume_step}...")

        folder = Path(corpus_folder)
        files = sorted([
            f for f in folder.rglob("*.txt")
            if f.is_file() and f.name not in excluded_files
        ])

        if not files:
            raise ValueError(f"Aucun fichier .txt trouvé dans le dossier : {corpus_folder}")

        loss_fn = nn.CrossEntropyLoss()
        chunk_size = self.context_length

        for epoch in range(start_epoch, start_epoch + epochs):
            total_loss = 0
            total_tokens = 0

            self.context_model_nn.train()
            self.decoder.train()
            self.embeddings.train()
            self.context_norm.train()

            for file_index, file_path in enumerate(files, 1):

                with open(file_path, "r", encoding="utf-8") as f:
                    text_content = f.read()

                if not text_content.strip():
                    continue

                corpus = self.tokenizer.encode(text_content)

                if len(corpus) < chunk_size + 1:
                    continue

                chunks = []
                for i in range(0, len(corpus) - chunk_size, chunk_size):
                    x = corpus[i : i + chunk_size + 1]
                    if len(x) < chunk_size + 1:
                        break
                    chunks.append(x)

                num_chunks = len(chunks)

                # Rendre le mélange reproductible au token près
                random.seed(42 + epoch * 10000 + file_index)
                random.shuffle(chunks)

                # 1. SAUT DE FICHIER : Si le step visé est au-delà de ce fichier, on passe
                if global_step + num_chunks <= resume_step:
                    global_step += num_chunks
                    continue

                # 2. POSITIONNEMENT EXACT : Si on est dans le fichier cible
                if global_step < resume_step:
                    skip_chunks = resume_step - global_step
                    chunks = chunks[skip_chunks:]
                    global_step = resume_step
                    print(f"Reprise dans {file_path.name} (saut de {skip_chunks} chunks sur {num_chunks}).")

                total_batches = (len(chunks) + batch_size - 1) // batch_size

                for batch_start in range(0, len(chunks), batch_size):
                    batch_chunks = chunks[batch_start : batch_start + batch_size]
                    current_batch_size = len(batch_chunks)

                    x_tensor = torch.tensor(batch_chunks, device=self.device)
                    tokens_embeds = self.embeddings(x_tensor)

                    self.context_vectors = torch.zeros(
                        current_batch_size,
                        self.number_context,
                        self.context_vectors_dim,
                        device=self.device
                    )

                    batch_start_time = time.perf_counter()
                    self.optimizer.zero_grad()

                    loss = 0
                    step_tokens = 0

                    with torch.amp.autocast("cuda"):
                        for token in range(x_tensor.size(1) - 1):
                            token_embed = tokens_embeds[:, token, :]

                            deltas, gamma = self.context_model_nn(
                                token_embed,
                                self.context_vectors
                            )

                            self.context_vectors = (
                                gamma * self.context_vectors
                                + (1.0 - gamma) * deltas
                            )

                            self.context_vectors = self.context_norm(
                                self.context_vectors
                            )

                            context = self.context_vectors.reshape(
                                current_batch_size,
                                -1
                            )

                            logits = self.decoder(context)
                            target = x_tensor[:, token + 1]

                            loss += loss_fn(logits, target)
                            step_tokens += current_batch_size

                    batch_time = time.perf_counter() - batch_start_time
                    tokens_per_second = step_tokens / batch_time if batch_time > 0 else 0

                    gpu_memory_allocated_mb = 0
                    gpu_memory_reserved_mb = 0
                    if self.device.type == "cuda":
                        gpu_memory_allocated_mb = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
                        gpu_memory_reserved_mb = torch.cuda.memory_reserved(self.device) / (1024 ** 2)

                    current_batch_number = batch_start // batch_size + 1
                    current_loss = loss / step_tokens

                    self.train_stats = {
                        "status": "training",
                        "epoch": epoch,
                        "file": file_path.name,
                        "batch": current_batch_number,
                        "total_batches": total_batches,
                        "global_step": global_step,
                        "batch_size": current_batch_size,
                        "context_length": chunk_size,
                        "loss": current_loss.item(),
                        "perplexity": torch.exp(current_loss.detach()).item(),
                        "tokens_in_batch": step_tokens,
                        "tokens_processed": total_tokens,
                        "tokens_per_second": tokens_per_second,
                        "batch_time": batch_time,
                        "learning_rate": self.optimizer.param_groups[0]["lr"],
                        "gpu_memory_allocated_mb": gpu_memory_allocated_mb,
                        "gpu_memory_reserved_mb": gpu_memory_reserved_mb,
                    }

                    if torch.isnan(loss):
                        print(f"Warning ! : Loss is nan dans {file_path.name}")
                        continue

                    loss_mean = loss / step_tokens

                    self.scaler.scale(loss_mean).backward()
                    self.scaler.unscale_(self.optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        list(self.context_model_nn.parameters()) +
                        list(self.embeddings.parameters()) +
                        list(self.decoder.parameters()) +
                        list(self.context_norm.parameters()),
                        max_norm=0.5
                    )

                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    total_loss += loss_mean.item() * current_batch_size

                    # Avancement exact du step global
                    previous_step = global_step
                    global_step += current_batch_size

                    if global_step // 20000 > previous_step // 20000:

                        success = False
                        attempts = 0
                        max_attempts = 5

                        while not success and attempts < max_attempts:
                            attempts += 1

                            try:
                                self.save(path=f"{save_path}_step_{global_step}")
                                success = True
                                print(f"Checkpoint sauvegardé {global_step}.")

                            except Exception as e:
                                print(f"Échec de sauvegarde ({attempts}/{max_attempts}) : {e}")

                        if not success:
                            print("ERREUR : impossible de sauvegarder le checkpoint.")

                        print(f"Checkpoint intermédiaire sauvegardé au step {global_step}")

            avg_loss = total_loss / global_step if global_step > 0 else 0
            perplexity = torch.exp(torch.tensor(avg_loss)).item()

            self.scheduler.step(avg_loss)

            self.context_model_nn.eval()
            self.decoder.eval()
            self.embeddings.eval()

            generated = self.generate(user_input=self.train_prompt, steps=100)

            message = (
                f"Epoch {epoch} | "
                f"Avg Loss: {avg_loss:.4f} | "
                f"Perplexity: {perplexity:.4f} | "
                f"{generated}"
            )
            print(message)

            self.history[epoch] = {
                "avg_loss": avg_loss,
                "perplexity": perplexity
            }
            self.save(path=save_path)

    @torch.no_grad()
    def get_context_vectors_batch(
        self,
        batch_tokens: torch.Tensor,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """
        Version batchée de get_context_vectors.

        Traite B séquences en parallèle, chacune avec son propre contexte indépendant
        qui évolue token par token (récurrence). Le forward du ContextNN profite
        du batch pour vectoriser les calculs (×30–×50 sur CPU vs boucle Python).

        Args:
            batch_tokens : Tensor [B, ctx_length] int64, sur le device du modèle ou CPU
            return_sequence : si True, retourne aussi la séquence des contextes intermédiaires

        Returns:
            [B, number_context, context_vectors_dim]  (contexte final)
            si return_sequence=True :
                (final [B, nc, cd], séquence [B, ctx_length, nc, cd])
        """
        # 1. S'assurer que le tensor est sur le bon device / bon dtype
        if batch_tokens.device != self.device:
            batch_tokens = batch_tokens.to(self.device)
        if batch_tokens.dtype != torch.long:
            batch_tokens = batch_tokens.long()

        B, L = batch_tokens.shape

        # 2. Contexte initial à zéro pour chaque séquence du batch
        context_vectors = torch.zeros(
            B,
            self.number_context,
            self.context_vectors_dim,
            device=self.device,
        )

        # 3. Mode eval (désactive le dropout, comme dans get_context_vectors)
        self.context_model_nn.eval()
        self.context_norm.eval()

        # 4. Une seule lookup d'embedding pour TOUT le batch
        #    [B, L] -> [B, L, embedding_dim]
        all_embeds = self.embeddings(batch_tokens)

        sequence = [] if return_sequence else None

        # 5. Boucle sur la longueur (la récurrence est inévitable),
        #    mais chaque itération traite B séquences d'un coup
        for t in range(L):
            token_embed = all_embeds[:, t]  # [B, embedding_dim]

            deltas, gamma = self.context_model_nn(
                token_embed,
                context_vectors,
            )

            context_vectors = (
                gamma * context_vectors
                + (1.0 - gamma) * deltas
            )
            context_vectors = self.context_norm(context_vectors)

            if return_sequence:
                sequence.append(context_vectors.clone())

        if return_sequence:
            # [L, B, nc, cd] -> [B, L, nc, cd]
            return context_vectors, torch.stack(sequence, dim=1)

        return context_vectors
    
    @torch.no_grad()
    def get_context_vectors(
        self,
        tokens: list[int],
        return_sequence: bool = False,
    ):
        
        # Contexte local (on ne touche pas à self.context_vectors)
        context_vectors = torch.zeros(
            1,
            self.number_context,
            self.context_vectors_dim,
            device=self.device,
        )

        # Mode eval pour désactiver le dropout
        self.context_model_nn.eval()
        self.context_norm.eval()

        sequence = [] if return_sequence else None

        for token in tokens:
            token_tensor = torch.tensor([token], device=self.device, dtype=torch.long)

            token_embed = self.embeddings(token_tensor)

            deltas, gamma = self.context_model_nn(
                token_embed, context_vectors
            )

            context_vectors = (
                gamma * context_vectors
                + (1.0 - gamma) * deltas
            )
            context_vectors = self.context_norm(context_vectors)

            if return_sequence:
                sequence.append(
                    context_vectors.squeeze(0).clone()
                )

        final_context = context_vectors.squeeze(0)

        if return_sequence:
            return final_context, torch.stack(sequence, dim=0)

        return final_context

    def save(self, path: str = "model_checkpoint"):
        checkpoint = {
            "model_state_dict": self.context_model_nn.state_dict(),
            "embedding_state_dict": self.embeddings.state_dict(),
            "decoder_state_dict": self.decoder.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "context_norm_state_dict": self.context_norm.state_dict(),

            # Hyperparamètres du modèle
            "hyperparameters": {
                "embedding_dim": self.embedding_dim,
                "number_context": self.number_context,
                "context_vector_dim": self.context_vectors_dim,
                "context_length": self.context_length,
                "context_nn_hidden_dim": self.context_nn_hidden_dim,
                "tokenizer_path": self.tokenizer_path,
            },
        }

        if hasattr(self, "scheduler") and self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, f"{path}.pth")

        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=4)

        self.model_base_path = path

    def load(self, path: str = "model_checkpoint"):
        checkpoint = torch.load(
            f"{path}",
            map_location=self.device
        )

        # Restaurer les hyperparamètres
        if "hyperparameters" in checkpoint:
            hyperparameters = checkpoint["hyperparameters"]

            self.tokenizer_path = hyperparameters["tokenizer_path"]

            self.embedding_dim = hyperparameters["embedding_dim"]
            self.number_context = hyperparameters["number_context"]
            self.context_vectors_dim = hyperparameters["context_vector_dim"]
            self.context_length = hyperparameters["context_length"]
            self.context_nn_hidden_dim = hyperparameters["context_nn_hidden_dim"]

            self.topk = hyperparameters.get(
                "topk",
                self.topk
            )

            self.temperature = hyperparameters.get(
                "temperature",
                self.temperature
            )

            self.epochs = hyperparameters.get(
                "epochs",
                self.epochs
            )

            self.batch_size = hyperparameters.get(
                "batch_size",
                self.batch_size
            )

            self.train_prompt = hyperparameters.get(
                "train_prompt",
                self.train_prompt
            )

            self.lr = hyperparameters.get(
                "lr",
                self.lr
            )

            self.weight_decay = hyperparameters.get(
                "weight_decay",
                self.weight_decay
            )

            self.decoder_hidden_dims = hyperparameters.get(
                "decoder_hidden_dims",
                [4096, 2048, 1024]
            )

            self.decoder_dropout = hyperparameters.get(
                "decoder_dropout",
                0.1
            )

            print("Hyperparamètres rechargés :")
            print(f"| tokenizer_path        = {self.tokenizer_path}")
            print(f"| embedding_dim         = {self.embedding_dim}")
            print(f"| number_context        = {self.number_context}")
            print(f"| context_vector_dim    = {self.context_vectors_dim}")
            print(f"| context_length        = {self.context_length}")
            print(f"| context_nn_hidden_dim = {self.context_nn_hidden_dim}")
            print(f"| topk                  = {self.topk}")
            print(f"| temperature           = {self.temperature}")
            print(f"| decoder_hidden_dims   = {self.decoder_hidden_dims}")
            print(f"| decoder_dropout       = {self.decoder_dropout}")

        # Recréer l'architecture avec les paramètres restaurés
        self.create_model()

        # Charger les poids
        loaders = {
            "model_state_dict": self.context_model_nn,
            "embedding_state_dict": self.embeddings,
            "decoder_state_dict": self.decoder,
            "optimizer_state_dict": self.optimizer,
            "scaler_state_dict": self.scaler,
            "context_norm_state_dict": self.context_norm,
        }

        for key, module in loaders.items():
            if key in checkpoint:
                module.load_state_dict(checkpoint[key])

        # Scheduler
        if "scheduler_state_dict" in checkpoint and hasattr(self, "scheduler"):
            self.scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

            print("Scheduler rechargé avec succès.")

        elif hasattr(self, "scheduler"):
            print(
                "Note : Aucun scheduler trouvé dans le checkpoint. "
                "Le scheduler repart à zéro."
            )

        # Mode train
        for module in [
            self.context_model_nn,
            self.embeddings,
            self.decoder,
        ]:
            module.train()

        # Historique
        history_path = Path(f"{path}.json")

        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                self.history = json.load(f)
        else:
            self.history = {}

        self.model_base_path = path

        print(f"Modèle chargé avec succès depuis : {path}")

    def fine_tune_chat(
        self,
        corpus_folder: str,
        epochs: int = 3,
        batch_size: int = 8,
        lr: float = 1e-5,
        weight_decay: float = 0.01,

        validation_split: float = 0.1,

        save_path: str = "fine_tune_chat",
        excluded_files: list[str] | None = None,

        resume_checkpoint: str | None = None,
        resume_step: int | None = None,
        resume_epoch: int | None = None,

        checkpoint_every: int = 250,

        max_grad_norm: float = 0.5,

        seed: int = 42,

        reset_optimizer: bool | None = None,
    ):
        if excluded_files is None:
            excluded_files = []

        # Configuration
        device = self.device

        use_amp = device.type == "cuda"

        # Chargement automatique d'un checkpoint
        resume_state = None

        if resume_checkpoint is not None:

            print("Chargement du checkpoint...")

            self.load(resume_checkpoint)

            print(f"Checkpoint chargé : {resume_checkpoint}")

        # Recherche de l'état spécifique au finetuning
        if resume_checkpoint is not None:
            state_path = Path(f"{resume_checkpoint}_ft_state.json")

            if state_path.exists():

                print(f"État de reprise trouvé : {state_path}")

                with open(state_path, "r", encoding="utf-8") as f:
                    resume_state = json.load(f)

                if resume_state.get("mode") != "fine_tune_chat":
                    raise ValueError("Le fichier de reprise n'est pas un état de fine-tuning de chat valide.")

                # Vérification éventuelle des valeurs demandées
                if resume_step is not None and resume_step != resume_state["global_step"]:

                    raise ValueError(f"resume_step={resume_step} ne correspond pas au checkpoint ({resume_state['global_step']}).")

                if resume_epoch is not None and resume_epoch != resume_state["checkpoint_epoch"]:

                    raise ValueError(f"resume_epoch={resume_epoch} ne correspond pas au checkpoint ({resume_state['checkpoint_epoch']}).")

                print("Reprise du fine-tuning :")
                print(f"- Epoch : {resume_state['checkpoint_epoch']}")
                print(f"- Batch : {resume_state['checkpoint_batch']}")
                print(f"- Global step : {resume_state['global_step']}")
                print(f"- Prochain : epoch={resume_state['next_epoch']} batch={resume_state['next_batch']}")
        else:

            # Aucun checkpoint FT fourni.

            # Si un step/epoch non nul est demandé sans étatde reprise, on refuse pour éviter une fausse reprise.
            if resume_step not in (None, 0):
                raise ValueError("resume_step > 0 nécessite un resume_checkpoint de fine-tuning avec son fichier _ft_state.json.")

            if resume_epoch not in (None, 0):
                raise ValueError("resume_epoch > 0 nécessite un resume_checkpoint de fine-tuning avec son fichier _ft_state.json.")


        if reset_optimizer is None:
            reset_optimizer = resume_state is None

        # Préparation optimizer
        trainable_parameters = (
            list(self.context_model_nn.parameters())
            + list(self.embeddings.parameters())
            + list(self.decoder.parameters())
            + list(self.context_norm.parameters())
        )

        # Création d'un nouvelle optimizer juste pour le finetuning
        if reset_optimizer:

            print("Création d'un nouvel optimizer pour le fine-tuning...")

            self.optimizer = torch.optim.AdamW(
                trainable_parameters,
                lr=lr,
                weight_decay=weight_decay
            )

            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=1,
            )

            self.scaler = torch.amp.GradScaler(
                "cuda",
                enabled=use_amp
            )

        # Fonction qui transforme conversation_0000.txt en une structure utilisable par pytorch
        def parse_chat_file(file_path: Path):

            # Ouverture du fichier de la conversation
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

            except Exception as e:

                print(f"[WARNING] Impossible de lire {file_path.name}: {e}")

                return None

            if not content.strip():
                return None

            # Recherche de la balise de l'instruction
            instruction_match = re.search(
                r"<instructions>\s*(.*?)\s*</instructions>",
                content,
                flags=re.IGNORECASE | re.DOTALL
            )

            instructions = None

            # Si instructions aux modèles, on les prends en compte
            if instruction_match:
                instructions = instruction_match.group(1).strip()

            # Recherche via regex de la balise utilisateur ou assistant
            message_pattern = re.compile(
                r"<(utilisateur|assistant)>\s*"
                r"(.*?)"
                r"\s*</\1>",
                flags=re.IGNORECASE | re.DOTALL
            )

            # Build de la conversation
            messages = []

            # Pour chaque balises assistant ou utilisateur
            for match in message_pattern.finditer(content):

                # On récupere le role et le contenue de la balise
                role = match.group(1).lower()
                text_content = match.group(2).strip()

                if not text_content:
                    continue

                messages.append(
                    {
                        "role": role,
                        "content": text_content
                    }
                )

            if not messages:
                return None

            # Création des tokens
            token_ids = []
            # Masque de la longueur de token_id, mais a la place des ids, c'est True ou False si le token compte pour la loss
            loss_mask = []

            # Fonction qui build la liste de tokens et le masque
            def add_text(
                text: str,
                contribute_to_loss: bool = False
            ):

                tokens = self.tokenizer.encode(text)

                token_ids.extend(tokens)

                loss_mask.extend([contribute_to_loss] * len(tokens))

            # Uniquement si il y a des instructions
            if instructions:

                add_text("<instructions>\n")

                add_text(instructions)

                add_text("\n</instructions>\n\n")

            # Pour chaque message
            for message in messages:
                # si c'est un message utilisateur, les tokens ne compte pas pour la loss
                role = message["role"]
                text_content = message["content"]

                is_assistant = role == "assistant"

                add_text(f"<{role}>\n", contribute_to_loss=False)

                add_text(text_content, contribute_to_loss=is_assistant)

                add_text(f"\n</{role}>\n\n", contribute_to_loss=is_assistant)


            if len(token_ids) < 2:
                return None

            response_token_count = sum(loss_mask)

            if response_token_count == 0:
                return None

            return {
                "tokens": token_ids,
                "mask": loss_mask,
                "file": file_path.name,
                "response_tokens": response_token_count,
            }

        # Chargement du dataset
        folder = Path(corpus_folder)

        files = sorted(
            [
                f
                for f in folder.rglob("*.txt")
                if (
                    f.is_file()
                    and f.name not in excluded_files
                )
            ]
        )

        if not files:
            raise ValueError(
                f"Aucun fichier .txt trouvé dans : "
                f"{corpus_folder}"
            )

        print(f"{len(files)} fichiers trouvés.")

        dataset = []

        invalid_files = 0

        for file_path in files:

            sample = parse_chat_file(file_path)

            if sample is None:
                invalid_files += 1
                continue

            dataset.append(sample)

        if not dataset:
            raise ValueError("Aucune conversation valide trouvée.")

        print(f"{len(dataset)} conversations valides.")

        if invalid_files:
            print(f"{invalid_files} fichiers ignorés.")

        # Générateur aléatoire pour mélanger le dataset
        split_rng = random.Random(seed)

        split_rng.shuffle(dataset)

        validation_count = int(
            len(dataset) * validation_split
        )

        if validation_split > 0 and validation_count == 0:
            validation_count = 1

        validation_dataset = dataset[
            :validation_count
        ]

        train_dataset = dataset[
            validation_count:
        ]

        if not train_dataset:
            raise ValueError("Le dataset d'entraînement est vide.")

        print(f"Train : {len(train_dataset)} conversations")

        print(f"Validation : {len(validation_dataset)} conversations")

        loss_fn = nn.CrossEntropyLoss(
            reduction="sum"
        )

        # Nombre de batches par epoch
        total_batches_per_epoch = (len(train_dataset) + batch_size - 1) // batch_size

        # Position de reprise
        if resume_state is not None:

            # Position exacte sauvegardée dans le checkpoint
            start_epoch = resume_state["next_epoch"]
            start_batch = resume_state["next_batch"]

            global_step = resume_state["global_step"]

            # Vérification de cohérence
            if resume_state["batch_size"] != batch_size:
                raise ValueError("Le batch_size utilisé pour reprendre le fine-tuning est différent de celui du checkpoint.")

            if resume_state["validation_split"] != validation_split:
                raise ValueError("Le validation_split est différent de celui utilisé lors du checkpoint.")

            if resume_state["seed"] != seed:
                raise ValueError("Le seed est différent de celui utilisé lors du checkpoint.")

            if resume_state["train_size"] != len(train_dataset):

                raise ValueError("Le nombre de conversations du dataset d'entraînement a changé depuis le checkpoint.")

        else:

            start_epoch = 0
            start_batch = 0
            global_step = 0

        # Fonction de finetune
        def process_conversation(
            sample,
            training: bool = True
        ):

            token_ids = sample["tokens"]
            target_mask = sample["mask"]

            # On passe d'une liste d'IDs à un tensor CUDA
            x = torch.tensor(
                token_ids,
                dtype=torch.long,
                device=device
            )

            # Conversion en embeddings
            embeddings = self.embeddings(x)

            # On mets les vecteurs de contextes à 0 car c'est une nouvelle conversation
            context_vectors = torch.zeros(
                1,
                self.number_context,
                self.context_vectors_dim,
                device=device
            )

            # Accumulation de la loss
            loss_sum = torch.zeros(
                (),
                device=device,
                dtype=torch.float32
            )

            # Compte les tokens assistants
            target_count = 0
            # Compte les tokens prédits exactes
            correct = 0

            # On parcourt tous les tokens sauf le derniers
            for token_index in range(
                x.size(0) - 1
            ):

                # On récupere l'embedding du token actuel
                token_embedding = embeddings[
                    token_index
                ].unsqueeze(0)

                # ContextNN
                deltas, gamma = self.context_model_nn(
                    token_embedding,
                    context_vectors
                )

                # Update des vecteurs
                context_vectors = (
                    gamma * context_vectors
                    + (1.0 - gamma) * deltas
                )

                # Normalisation des vecteurs
                context_vectors = self.context_norm(
                    context_vectors
                )

                # Verification si le token suivant est une réponse assistant 
                target_index = token_index + 1

                # Si token utilisateur, on calcule pas de loss et on skip
                if not target_mask[target_index]:
                    continue

                # Decoder uniquement quand nécessaire
                context = context_vectors.reshape(1, -1)

                # Récupération des logits du decoder
                logits = self.decoder(context)

                # Le vrai prochain token
                target = x[
                    target_index
                ].view(1)

                # Mesure quelle probabilité le modèle avait donnée au bon token
                token_loss = loss_fn(
                    logits,
                    target
                )

                # Accumulation de la lost
                loss_sum += token_loss

                # On prend le token auquel le modèle attribue la plus grande probabilité
                predicted = torch.argmax(
                    logits,
                    dim=-1
                )

                # On compte les prédictions exactes
                correct += int(
                    predicted.item() == target.item()
                )

                target_count += 1

            return (
                loss_sum,
                target_count,
                correct,
                len(token_ids)
            )

        # Evaluation du modèle, calcule la loss, perplexity, accuracy et le nombre de tokens sans modifications des poids
        @torch.no_grad()
        def evaluate_chat(dataset_to_evaluate):

            self.context_model_nn.eval()
            self.decoder.eval()
            self.embeddings.eval()
            self.context_norm.eval()

            total_loss = 0.0
            total_targets = 0
            total_correct = 0
            total_input_tokens = 0

            for sample in dataset_to_evaluate:

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp
                ):

                    (
                        loss_sum,
                        target_count,
                        correct,
                        input_tokens
                    ) = process_conversation(
                        sample,
                        training=False
                    )

                total_loss += loss_sum.item()

                total_targets += target_count

                total_correct += correct

                total_input_tokens += input_tokens

            if total_targets == 0:

                return {
                    "loss": 0.0,
                    "perplexity": 0.0,
                    "accuracy": 0.0,
                    "target_tokens": 0,
                    "input_tokens": total_input_tokens,
                }

            average_loss = (
                total_loss
                / total_targets
            )

            perplexity = float(
                torch.exp(
                    torch.tensor(
                        average_loss
                    )
                ).item()
            )

            accuracy = (
                total_correct
                / total_targets
            )

            return {
                "loss": average_loss,
                "perplexity": perplexity,
                "accuracy": accuracy,
                "target_tokens": total_targets,
                "input_tokens": total_input_tokens,
            }

        # Historique
        if not hasattr(
            self,
            "chat_history"
        ):
            self.chat_history = {}

        # Si on reprend un fine-tuning existant, récupérer son historique.
        history_path = Path(
            f"{save_path}_history.json"
        )

        if resume_state is not None and history_path.exists():

            with open(history_path, "r", encoding="utf-8") as f:
                self.chat_history = json.load(f)

            print(f"Historique FT repris depuis : {history_path}")

        # Combien de passage sur le dataset
        for epoch_offset in range(epochs):

            epoch = start_epoch + epoch_offset
            
            # Mélange reproductible de l'epoch
            epoch_dataset = list(
                train_dataset
            )

            # Fabrication d'un générateur aléatoire avec seed différent pour chaque epoch
            epoch_rng = random.Random(seed + (epoch + 18) * 10000)

            # Mélange des conversations
            epoch_rng.shuffle(epoch_dataset)

            # Calcul du nombre de batch arrondi au supérieur
            total_batches = (
                len(epoch_dataset)
                + batch_size
                - 1
            ) // batch_size

            # Mode entraînement
            self.context_model_nn.train()
            self.decoder.train()
            self.embeddings.train()
            self.context_norm.train()

            epoch_loss_sum = 0.0
            epoch_target_tokens = 0
            epoch_correct = 0
            epoch_input_tokens = 0

            epoch_start_time = time.perf_counter()

            print(f"Fine-tuning epoch {epoch}")
            print(f"{len(epoch_dataset)} conversations")

            # Parcours les batchs
            for batch_index in range(total_batches):

                if epoch == start_epoch and batch_index < start_batch:
                    continue

                # chaque itération = une maj de l'optimizer
                
                batch_start = batch_index * batch_size

                # On récupère les conversation 1 -> 8 puis 9 -> 16 pour un batch_size à 8
                batch_samples = epoch_dataset[
                    batch_start:
                    batch_start + batch_size
                ]

                # Nombre de tokens cible
                batch_target_tokens = sum(
                    sample["response_tokens"]
                    for sample in batch_samples
                )

                if batch_target_tokens == 0:
                    continue

                batch_input_tokens = sum(
                    len(sample["tokens"])
                    for sample in batch_samples
                )

                batch_start_time = time.perf_counter()

                # On efface les gradients du batch précédent
                self.optimizer.zero_grad(set_to_none=True)

                batch_loss_value = 0.0
                batch_targets_processed = 0
                batch_correct = 0

                valid_batch = True

                # chaque conversation possède son propre contexte
                for sample in batch_samples:

                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=use_amp
                    ):

                        # Calcul de la conversation
                        (
                            loss_sum,
                            target_count,
                            correct,
                            input_tokens
                        ) = process_conversation(
                            sample,
                            training=True
                        )

                    if not torch.isfinite(loss_sum):

                        print(f"[WARNING] Loss non-finie dans {sample['file']}")

                        valid_batch = False

                        break

                    # On normalise par le nombre total de tokens assistant du batch.
                    normalized_loss = (
                        loss_sum
                        / batch_target_tokens
                    )

                    # Backward
                    self.scaler.scale(
                        normalized_loss
                    ).backward()

                    batch_loss_value += (
                        loss_sum.detach().item()
                    )

                    batch_targets_processed += (
                        target_count
                    )

                    batch_correct += correct

                # Batch invalide
                if not valid_batch:

                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                    continue

                # On remet les gradients dans leur vraie échelle.
                self.scaler.unscale_(
                    self.optimizer
                )

                grad_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        max_norm=max_grad_norm
                    )
                )

                # Mise à jours des poids
                self.scaler.step(
                    self.optimizer
                )

                self.scaler.update()

                # Step global
                global_step += 1

                batch_time = time.perf_counter() - batch_start_time

                # Erreur moyenne par token
                batch_loss = batch_loss_value / batch_targets_processed

                # Perplexity
                batch_perplexity = float(
                    torch.exp(
                        torch.tensor(
                            batch_loss
                        )
                    ).item()
                )

                # tokens correctement prédits / tokens assistant totaux
                batch_accuracy = (
                    batch_correct
                    / batch_targets_processed
                    if batch_targets_processed > 0
                    else 0.0
                )

                # Epoch metrics
                epoch_loss_sum += (
                    batch_loss_value
                )

                epoch_target_tokens += (
                    batch_targets_processed
                )

                epoch_correct += batch_correct

                epoch_input_tokens += (
                    batch_input_tokens
                )

                # Token par seconde
                tokens_per_second = (
                    batch_input_tokens
                    / batch_time
                    if batch_time > 0
                    else 0
                )

                response_tokens_per_second = (
                    batch_targets_processed
                    / batch_time
                    if batch_time > 0
                    else 0
                )

                # GPU
                gpu_memory_allocated_mb = 0

                gpu_memory_reserved_mb = 0

                if device.type == "cuda":

                    gpu_memory_allocated_mb = (
                        torch.cuda.memory_allocated(
                            device
                        )
                        / (1024 ** 2)
                    )

                    gpu_memory_reserved_mb = (
                        torch.cuda.memory_reserved(
                            device
                        )
                        / (1024 ** 2)
                    )

                # Stats exposées pour le dashboard
                self.train_stats = {
                    "status": "fine_tuning_chat",

                    "epoch": epoch,
                    "batch": batch_index + 1,
                    "total_batches": total_batches,

                    "global_step": global_step,

                    "conversations_in_batch": len(
                        batch_samples
                    ),

                    "context_length": self.context_length,

                    "loss": batch_loss,

                    "perplexity": batch_perplexity,

                    "accuracy": batch_accuracy,

                    "response_tokens": (
                        batch_targets_processed
                    ),

                    "input_tokens": (
                        batch_input_tokens
                    ),

                    "tokens_per_second": (
                        tokens_per_second
                    ),

                    "response_tokens_per_second": (
                        response_tokens_per_second
                    ),

                    "batch_time": batch_time,

                    "learning_rate":
                        self.optimizer.param_groups[0]["lr"],

                    "gradient_norm": float(
                        grad_norm.item()
                    ),

                    "gpu_memory_allocated_mb":
                        gpu_memory_allocated_mb,

                    "gpu_memory_reserved_mb":
                        gpu_memory_reserved_mb,
                }

                print(
                    f"[FT] "
                    f"epoch={epoch} "
                    f"batch={batch_index + 1}/{total_batches} "
                    f"step={global_step} "
                    f"loss={batch_loss:.4f} "
                    f"ppl={batch_perplexity:.2f} "
                    f"acc={batch_accuracy * 100:.2f}% "
                    f"tok/s={tokens_per_second:.0f}"
                )

                # Checkpoint
                scheduled_checkpoint = (
                    global_step > 0
                    and global_step % checkpoint_every == 0
                )
                requested_checkpoint = self._checkpoint_requested.is_set()

                if scheduled_checkpoint or requested_checkpoint:

                    self._checkpoint_requested.clear()

                    checkpoint_suffix = (
                        f"step_{global_step}"
                        if scheduled_checkpoint
                        else f"manual_step_{global_step}"
                    )
                    checkpoint_path = f"{save_path}_{checkpoint_suffix}"

                    # Sauvegarde du modèle
                    self.save(path=checkpoint_path)

                    next_epoch = epoch
                    next_batch = batch_index + 1

                    # Si le batch courant est le dernier de l'epoch, la prochaine reprise commence à l'epoch suivant.
                    if next_batch >= total_batches:

                        next_epoch = epoch + 1
                        next_batch = 0

                    # Etat précis de reprise
                    resume_information = {
                        "mode": "fine_tune_chat",

                        # Informations du checkpoint actuel
                        "checkpoint_epoch": epoch,
                        "checkpoint_batch": batch_index,
                        "global_step": global_step,

                        # Position exacte où recommencer
                        "next_epoch": next_epoch,
                        "next_batch": next_batch,

                        # Configuration nécessaire pour reproduire exactement le parcours du dataset
                        "batch_size": batch_size,
                        "validation_split": validation_split,
                        "seed": seed,

                        "train_size": len(train_dataset),
                        "validation_size": len(validation_dataset),

                        "total_batches": total_batches,

                        "learning_rate": lr,
                        "weight_decay": weight_decay,
                    }

                    # Sauvgarde de l'état
                    state_path = Path(f"{checkpoint_path}_ft_state.json")

                    with open(state_path, "w", encoding="utf-8") as f:
                        json.dump(resume_information, f, indent=4, ensure_ascii=False)

                    print(f"[CHECKPOINT FINAL] {checkpoint_path}")
                    
            # Fin epoch
            if epoch_target_tokens > 0:

                train_loss = (
                    epoch_loss_sum
                    / epoch_target_tokens
                )

                train_perplexity = float(
                    torch.exp(
                        torch.tensor(
                            train_loss
                        )
                    ).item()
                )

                train_accuracy = (
                    epoch_correct
                    / epoch_target_tokens
                )

            else:

                train_loss = 0.0
                train_perplexity = 0.0
                train_accuracy = 0.0

            # Validation
            validation_metrics = None

            if validation_dataset:

                validation_metrics = evaluate_chat(validation_dataset)

                validation_loss = validation_metrics["loss"]

                # Si la validation loss ne baisse plus LR x0.5
                self.scheduler.step(validation_loss)

            else:

                self.scheduler.step(train_loss)

            # Remettre en mode train
            self.context_model_nn.train()
            self.decoder.train()
            self.embeddings.train()
            self.context_norm.train()

            # Historique
            self.chat_history[
                str(epoch)
            ] = {
                "train_loss": train_loss,
                "train_perplexity": train_perplexity,
                "train_accuracy": train_accuracy,

                "train_target_tokens": epoch_target_tokens,

                "train_input_tokens": epoch_input_tokens,

                "validation": validation_metrics,

                "learning_rate": self.optimizer.param_groups[0]["lr"],

                "global_step": global_step,

                "epoch_time": (time.perf_counter() - epoch_start_time),
            }

            # Affichage epoch
            print(f"Epoch {epoch} terminé")


            # Sauvegarde historique FT
            history_path = Path(
                f"{save_path}_history.json"
            )

            with open(
                history_path,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    self.chat_history,
                    f,
                    indent=4,
                    ensure_ascii=False
                )

            # Checkpoint de fin d'epoch
            epoch_checkpoint = (f"{save_path}_epoch_{epoch}_step_{global_step}")

            self.save(path=epoch_checkpoint)

            print(f"[CHECKPOINT FINAL] {epoch_checkpoint}")

        return self.chat_history

def get_registration_infos() -> dict:
    return {
        "model": Model,
        "name": "v_1_1_0"
    }