from dataclasses import dataclass
from inference_motor.model_v_1_1_0 import Model as Model_v_1_1_0
from torch import Tensor
import math
from collections import Counter
import torch.nn.functional as F
import torch
import os
import glob
import random
import time
from inference_motor.store_v_1_1_0 import SequenceStore

@dataclass
class Sequence:
    sequence : list[int]
    next_token : int
    sequence_vectors : Tensor

class SeqModel:
    def __init__(
        self,
        # Parametres
        ctx_length : int = 256,

        # Parametres du modèle
        model : Model_v_1_1_0 = None,

        # Parametres avancées des tokens
        padding_token_id : int = 1,
        space_token_id : int = 2,

        # Caching settings
        cache_size : int = 300,

    ):
        self.ctx_length : int = ctx_length

        self.padding_token_id : int = padding_token_id
        self.space_token_id : int = space_token_id

        self.model : Model_v_1_1_0 = model

        self.sequences : list[Sequence] = []

        self.cache : list[Sequence] = []

    def use_store(self, path: str) -> SequenceStore:
        self.sequences = SequenceStore(
            path=path,
            number_context=self.model.number_context,
            context_vector_dim=self.model.context_vectors_dim,
            ctx_length=self.ctx_length,
            padding_token_id=self.padding_token_id,
        )
        print(f"Store ouvert : {len(self.sequences)} séquences")
        return self.sequences

    def pad_sequence(self, seq : list[int], truncate : bool = True) -> list[int]:
        """
        Retourne une séquence de token de longueur self.ctx_length complété avec des tokens de padding.

        Args:
            seq (list[int]) : Séquence de token à compléter
            truncate (bool) (default : True) : Si la séquence est trop longue, couper le début

        Returns:
            list[int] : La séquence complétée
        """

        if truncate and len(seq) >= self.ctx_length:
            return seq[-self.ctx_length:]

        padding = [self.padding_token_id] * (self.ctx_length - len(seq))
        return padding + seq
    
    def build_sequences(self, corpus : list[int], save_in_model : bool = True, save_in_file : bool = False) -> list[Sequence]:
        """
        Retourne une liste avec les séquence prete pour le modèle.

        Args:
            corpus (list[int]) : Texte tokenizé
            save_in_model (bool) : Sauvgarde les séquences dans le modele 
            save_in_file (bool) : Sauvgarde les séquences dans un fichier
        
        Returns:
            list[Sequence] : Une liste avec toutes les séquences
        """

        sequences : list[Sequence] = []

        # Parcours autant d'indice qu'il y a de token dans le corpus
        for i_token in range(len(corpus)):

            # Récupere le token prédit = indice actuel
            predicted_token : int = corpus[i_token]

            # Quand la séquence commence (maxiumum entre 0 et l'indice actuel moins la longueur de contexte)
            start = max(0, i_token - self.ctx_length)

            # Créé la séquence qui démarre du départ et qui va jusqu'au token actuel
            ctx = corpus[start:i_token]
            # Ajoute du padding sur les séquences trop courtes
            ctx = self.pad_sequence(ctx, truncate=True)

            # Verifie si le token prédit n'est pas None
            if predicted_token is None:
                continue

            # Verifie si le ctx n'est pas que des tokens padding
            if ctx == [self.padding_token_id] * self.ctx_length:
                continue 

            # print(f"{self.model.tokenizer.decode(ctx)} -> {self.model.tokenizer.decode([predicted_token])}")
            print(f"{ctx} -> {predicted_token}")

            ctx_vectors : Tensor = self.model.get_context_vectors(ctx)

            sequence : Sequence = Sequence(sequence=ctx, next_token=predicted_token, sequence_vectors=ctx_vectors)

            sequences.append(sequence)

        if save_in_model:
            self.sequences += sequences

        return sequences

    def build_sequences_batched(
        self,
        corpus: list[int],
        stride: int = 4,
        batch_size: int = 64,
        min_real_tokens: int = 4,
    ) -> list[Sequence]:
        """
        Version batchée de build_sequences.
        stride=4 → 1 séquence sur 4 (÷4 volume, perte quasi-nulle).
        batch_size=64 → 64 forwards d'un coup (×30–×50 sur CPU).
        sequence_vectors en fp16 (÷2 RAM et I/O).
        """
        items: list[tuple[list[int], int]] = []
        for i_token in range(0, len(corpus), stride):
            start = max(0, i_token - self.ctx_length)
            ctx = self.pad_sequence(corpus[start:i_token], truncate=True)

            n_real = sum(1 for t in ctx if t != self.padding_token_id)
            if n_real < min_real_tokens:
                continue

            items.append((ctx, corpus[i_token]))

        if not items:
            return []

        print(f"[BUILD] {len(items)} items (stride={stride}, batch={batch_size})")

        sequences: list[Sequence] = []
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            ctx_batch = torch.tensor([c for c, _ in batch], dtype=torch.long)

            vectors = self.model.get_context_vectors_batch(ctx_batch)  # [B, 24, 256]

            for (ctx, next_tok), vec in zip(batch, vectors):
                sequences.append(Sequence(
                    sequence=ctx,
                    next_token=next_tok,
                    sequence_vectors=vec.detach().cpu().to(torch.float16),
                ))

            if (i // batch_size) % 10 == 0:
                print(f"  [{i}/{len(items)}]")

        return sequences

    def build_and_append(self, corpus, store, stride=4, batch_size=64, min_real_tokens=4):
        """Build par batchs et append au store. Crash-safe : tout ce qui est append-é reste."""
        items = []
        for i in range(0, len(corpus), stride):
            start = max(0, i - self.ctx_length)
            ctx = self.pad_sequence(corpus[start:i], truncate=True)
            if sum(1 for t in ctx if t != self.padding_token_id) < min_real_tokens:
                continue
            items.append((ctx, corpus[i]))

        if not items:
            return 0

        total_added = 0
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            ctx_tensor = torch.tensor([c for c, _ in batch], dtype=torch.long)
            vectors = self.model.get_context_vectors_batch(ctx_tensor)

            batch_seqs = [
                Sequence(sequence=ctx, next_token=tok,
                        sequence_vectors=vec.detach().cpu().to(torch.float16))
                for (ctx, tok), vec in zip(batch, vectors)
            ]
            store.append(batch_seqs)
            total_added += len(batch_seqs)

        return total_added

    def save_shard(
        self,
        sequences: list[Sequence],
        shard_path: str,
        manifest_path: str,
        source_file: str,
    ) -> None:
        """
        Sauvegarde atomique d'un shard + ligne append-only dans le manifeste.
        Si crash : soit l'ancien shard, soit le nouveau, jamais un fichier corrompu.
        """
        import json
        from datetime import datetime

        os.makedirs(os.path.dirname(os.path.abspath(shard_path)), exist_ok=True)

        tmp = shard_path + ".tmp"
        torch.save(sequences, tmp)
        os.replace(tmp, shard_path)  # atomique

        with open(manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "source": source_file,
                "shard": shard_path,
                "n_seq": len(sequences),
                "ts": datetime.now().isoformat(),
            }) + "\n")

        print(f"✓ Shard sauvé : {shard_path} ({len(sequences)} séquences)")

    def get_ngrams(self, tokens: list[int], n: int) -> list[tuple[int, ...]]:
        if len(tokens) < n:
            return []
        return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]

    def simple_similarity(self, input_a : list[int], input_b : list[int], ngram : int = 2, length_factor : float = 0.2, matches_factor : float = 0.8, ngram_factor : float = 0.5) -> float:
        """
        Calcule la similarité simple (sans le sens sémantique) entre deux séquences

        Args:
            input_a (list[int]) : Premiere input pour comparer
            input_b (list[int]) : Deuxième input pour comparer
        
        Return:
            float : Le score entre 0 et 1 de similaritude
        """

        # Check si les longeurs correspondent
        len_score : float = 0

        clean_a = [tok for tok in input_a if tok != self.padding_token_id and tok != self.space_token_id]
        clean_b = [tok for tok in input_b if tok != self.padding_token_id and tok != self.space_token_id]

        len_a : int = len(clean_a)
        len_b : int = len(clean_b)

        # Evite la division par 0 si les deux sont des sequences avec que des paddings
        if max(len_a, len_b) == 0:
            return 1.0

        # Score entre 0 et 1
        ratio : float = min(len_a, len_b) / max(len_a, len_b)

        len_score : float = ratio


        # Score de matchs
        matches : float = 0.0
        matched_b: set[int] = set() # Verouilles les index déjà utilisés

        approximation_position : int = math.ceil(max(len_a, len_b) / min(len_a, len_b))
        relative_tolerance : float = approximation_position / (max(len_a, len_b) - 1) if max(len_a, len_b) > 1 else 0.0
        
        # Calcul de l'approximation pour savoir si deux tokens sont proches
        for t_pos, t in enumerate(clean_a):

            t_relative_position : float = t_pos / (len_a - 1) if len_a > 1 else 0.5
            
            # print(f"{t_relative_position} -> {t_pos} ({t})")

            if not t in clean_b:
                continue

            # Variables pour mémoriser le meilleur candidat dans les bornes
            best_target_pos : int = -1
            best_distance : float = float('inf')

            for target_t_pos, target_t in enumerate(clean_b):
                if t != target_t:
                    continue

                target_t_relative_position : float = target_t_pos / (len_b - 1) if len_b > 1 else 0.5
                
                lower_bound : float = target_t_relative_position - relative_tolerance
                upper_bound : float = target_t_relative_position + relative_tolerance

                in_bound : bool = lower_bound <= t_relative_position <= upper_bound

                if in_bound:
                    distance: float = abs(t_relative_position - target_t_relative_position)

                    if distance < best_distance:
                        best_distance = distance
                        best_target_pos = target_t_pos

            if best_target_pos != -1:
                matched_b.add(best_target_pos)
                
                # 1.0 si distance == 0, descend jusqu'à 0.5 au bord des bornes
                match_quality: float = 1.0 - 0.5 * (best_distance / relative_tolerance) if relative_tolerance > 0 else 1.0
                matches += match_quality

        matches_ratio: float = matches / min(len_a, len_b)

        # Similarité par ngram
        ngrams_a = self.get_ngrams(clean_a, ngram)
        ngrams_b = self.get_ngrams(clean_b, ngram)
        
        min_ngrams = min(len(ngrams_a), len(ngrams_b))
        if min_ngrams == 0:
            return 0.0  # Neutre si une phrase est trop courte pour faire des n-grams
        
        # L'intersection (&) garde le minimum d'occurrences communes de chaque n-gram
        common = Counter(ngrams_a) & Counter(ngrams_b)
        matches = sum(common.values())
        
        ngram_score : float = matches / min_ngrams


        total_weight = matches_factor + length_factor + ngram_factor
        final_score = (
            matches_ratio * matches_factor 
            + len_score * length_factor 
            + ngram_score * ngram_factor
        ) / total_weight

        return final_score

    def sementic_similarity(self, vector_a : Tensor, vector_b : Tensor) -> float:
            """
            Calcule la similarité sémentique entre deux vecteurs de contexte de deux séquences
    
            Args:
                vector_a (Tensor) : Premiere vecteur pour comparer
                vector_b (Tensor) : Deuxième vecteur pour comparer
            
            Return:
                float : Le score entre 0 et 1 de similaritude
            """

            # Mettre les deux tensors sur le meme device
            if vector_a.device != vector_b.device:
                vector_b = vector_b.to(vector_a.device)

            # Normalisation
            norm_a = F.normalize(vector_a, dim=-1)  # Shape: [24, 256]
            norm_b = F.normalize(vector_b, dim=-1)  # Shape: [24, 256]

            # Produit matriciel vers [24, 24]
            sim_matrix = torch.matmul(norm_a, norm_b.T)

            # Meilleur match pour chaque vecteur de A et de B
            max_a_to_b = sim_matrix.max(dim=1).values.mean()
            max_b_to_a = sim_matrix.max(dim=0).values.mean()

            # Moyenne symétrique (entre -1 et 1) entre 0.0 et 1.0
            raw_score = ((max_a_to_b + max_b_to_a) / 2.0).item()
            # On applique une puissance 1.5 ou 2 pour enlever le bruit de fond
            clean_score = max(0.0, min(1.0, raw_score))
            return clean_score ** 1.5

    def suffix_similarity(self, seq_a: list[int], seq_b: list[int], n: int = 4) -> float:
        """
        Compare strictement les `n` derniers tokens des deux séquences (sans padding).
        Donne un poids plus fort aux tokens les plus proches de la fin.
        Retourne un score entre 0.0 et 1.0.
        """
        # On retire uniquement le padding (on GARDE les espaces/retours à la ligne car ils structurent la fin !)
        clean_a = [t for t in seq_a if t != self.padding_token_id]
        clean_b = [t for t in seq_b if t != self.padding_token_id]

        if not clean_a or not clean_b:
            return 0.0

        # On prend les `n` derniers tokens de chaque séquence
        tail_a = clean_a[-n:]
        tail_b = clean_b[-n:]

        # Si l'une est plus courte que n, on aligne par la droite (la fin)
        min_len = min(len(tail_a), len(tail_b))
        tail_a = tail_a[-min_len:]
        tail_b = tail_b[-min_len:]

        score = 0.0
        max_possible_score = 0.0

        # Poids progressif : le dernier token (-1) vaut plus que (-2), etc.
        for i in range(min_len):
            weight = i + 1  # Ex: pour n=4 -> poids [1, 2, 3, 4] (4 = tout dernier token)
            max_possible_score += weight
            if tail_a[i] == tail_b[i]:
                score += weight

        return score / max_possible_score

    def compute_batch_similarity(self, vector_a: torch.Tensor, bucket: list) -> torch.Tensor:
        """
        Calcule la similarité symétrique sur tout le bucket en une seule opération.
        vector_a : [SeqA, 256] (ex:)
        bucket : liste de 500 objets Sequence (chacun ayant sequence_vectors de shape)
        Retourne : un tenseur 1D de 500 scores [500]
        """
        # 1. Empiler les 500 matrices en un tenseur 3D : [500, 24, 256]
        batch_b = torch.stack([seq.sequence_vectors for seq in bucket])

        # 2. Aligner le device (CPU/GPU)
        if vector_a.device != batch_b.device:
            batch_b = batch_b.to(vector_a.device)

        # 3. Normalisation sur la dernière dimension (256)
        norm_a = F.normalize(vector_a, dim=-1)    # Shape: [SeqA, 256]
        norm_b = F.normalize(batch_b, dim=-1)     # Shape: [500, 24, 256]

        # 4. Produit matriciel en batch : [SeqA, 256] x [500, 256, 24] -> [500, SeqA, 24]
        # PyTorch diffuse (broadcast) automatiquement norm_a sur les 500 éléments
        sim_matrix = torch.matmul(norm_a, norm_b.transpose(1, 2))

        # 5. Meilleur match pour chaque vecteur de A (dim=2) et de B (dim=1)
        max_a_to_b = sim_matrix.max(dim=2).values.mean(dim=1)  # Shape: [500]
        max_b_to_a = sim_matrix.max(dim=1).values.mean(dim=1)  # Shape: [500]

        # 6. Moyenne symétrique, clamp entre [0.0, 1.0] et puissance 1.5
        raw_scores = (max_a_to_b + max_b_to_a) / 2.0
        clean_scores = torch.clamp(raw_scores, min=0.0, max=1.0)
        
        return clean_scores ** 1.5

    def save_sequences(self, file_path: str) -> None:
        """
        Sauvegarde toutes les séquences (tokens + tenseurs) dans un fichier .pt
        
        Args:
            file_path (str) : Chemin de la sauvgarde

        Returns:
            None
        """
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        
        # Sécurité : on détache les tenseurs du graphe PyTorch et on les passe sur CPU avant de sauver
        clean_sequences = [
            Sequence(
                sequence=seq.sequence,
                next_token=seq.next_token,
                sequence_vectors=seq.sequence_vectors.detach().cpu()
            )
            for seq in self.sequences
        ]
        torch.save(clean_sequences, file_path)
        print(f"Séquences sauvegardées avec succès dans : {file_path}")

    def load_sequences(self, file_path: str) -> None:
        """
        Recharge les séquences depuis un fichier .pt
        
        Args:
            file_path (str) : Chemin de la sauvgarde

        Returns:
            None
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Fichier introuvable : {file_path}")
            
        self.sequences = torch.load(file_path, weights_only=False)
        print(f"{len(self.sequences)} séquences chargées depuis : {file_path}")
    
    def similarity(
        self,
        seq_a : list[int],
        seq_b : Sequence,
        simple_similarity_factor : float = 0.3,
        sementic_similarity_factor : float = 0.7,
    ) -> int:

        seq_a_vectors : Tensor = self.model.get_context_vectors(seq_a)
        seq_b_vectors : Tensor = seq_b.sequence_vectors

        sem_sim : float = self.sementic_similarity(vector_a=seq_a_vectors, vector_b=seq_b_vectors)
        lex_sim : float = self.simple_similarity(input_a=seq_a, input_b=seq_b.sequence)

        total_factor : float = simple_similarity_factor + sementic_similarity_factor

        score : float = (lex_sim * simple_similarity_factor + sem_sim * sementic_similarity_factor) / total_factor

        return score

    def get_random_sample(self, items: list, n: int, black_list: list) -> list:
        """
        Récupère n instances de classes aléatoires sans doublons en excluant black_list.
        Vérification en O(1) grâce à id().
        """
        total_len = len(items)
        
        # On convertit la black_list en un ensemble d'identifiants mémoire en O(len(black_list)).
        # Cela contourne le fait que les classes ne soient pas toujours "hashables" 
        # et garantit une recherche en O(1).
        blocked_ids = {id(obj) for obj in black_list}

        if total_len - len(blocked_ids) < n:
            raise ValueError("Pas assez d'éléments disponibles hors de la black_list.")

        result = []
        seen_indices = set()

        while len(result) < n:
            idx = random.randrange(total_len)
            
            if idx not in seen_indices:
                seen_indices.add(idx)
                item = items[idx]
                
                # Vérification instantanée en O(1) sur l'adresse mémoire de l'objet
                if id(item) not in blocked_ids:
                    result.append(item)

        return result

    def combined_score(self, max_sim: float, count: int, alpha: float = 2.0, k: float = 10.0) -> float:
        """
        Combine qualité (max) et support (count).
        
        - alpha > 1 : pénalise les max faibles (0.6² = 0.36, 0.9² = 0.81)
        - k : nombre de matches auquel on atteint ~63% de confiance max
            (k=10 → 10 matches = 0.63, 30 matches = 0.95, 100 matches = 0.999)
        """
        quality = max_sim ** alpha
        evidence = 1.0 - math.exp(-count / k)
        return quality * evidence

    def generate(
        self,
        prompt: list[int],
        num_batches: int = 20,
        batch_size: int = 500,
        top_n: int = 40,
        threshold: float = 0.25,
        w_sem: float = 0.30,
        w_lex: float = 0.25,
        w_suf: float = 0.45,
        suffix_n: int = 8,
        rank_alpha: float = 2.0,
        rank_k: float = 10.0,
        min_max: float = 0.7,
        seed: int | None = None,
        verbose: bool = True,
    ):
        rng = random.Random(seed) if seed is not None else random

        prompt_vectors = self.model.get_context_vectors(prompt).unsqueeze(0)

        token_agg: dict[int, dict] = {}

        # Mélange une seule fois → couverture sans doublon
        indices = list(range(len(self.sequences)))
        random.shuffle(indices)

        total_batches = (len(indices) + batch_size - 1) // batch_size
        num_batches = min(num_batches, total_batches)

        if verbose:
            print(f"[KNN] {num_batches} batches × {batch_size} sur {len(self.sequences)} séquences")

        for b in range(num_batches):
            start = b * batch_size
            end = min(start + batch_size, len(indices))
            batch = [self.sequences[i] for i in indices[start:end]]

            # Score sémantique vectorisé
            sem_scores = self.compute_batch_similarity(prompt_vectors, batch)

            # Score lex + suffix
            for seq, sem in zip(batch, sem_scores.tolist()):
                lex = self.simple_similarity(prompt, seq.sequence)
                suf = self.suffix_similarity(prompt, seq.sequence, n=suffix_n)

                score = sem * w_sem + lex * w_lex + suf * w_suf
                if score < threshold:
                    continue

                tok = seq.next_token
                if tok not in token_agg:
                    token_agg[tok] = {"score": 0.0, "count": 0, "max": 0.0}
                token_agg[tok]["score"] += score
                token_agg[tok]["count"] += 1
                if score > token_agg[tok]["max"]:
                    token_agg[tok]["max"] = score

        for info in token_agg.values():
            info["final"] = self.combined_score(
                max_sim=info["max"], count=info["count"], alpha=rank_alpha, k=rank_k
            )

        ranked = sorted(
            [(tok, info) for tok, info in token_agg.items() if info["max"] >= min_max],
            key=lambda kv: kv[1]["final"],
            reverse=True,
        )[:top_n]

        final_sum = sum(info["final"] for _, info in ranked)
        if final_sum > 0:
            for _, info in ranked:
                info["final"] /= final_sum

        if verbose and ranked:
            count_total = sum(info["count"] for _, info in ranked)
            print(f"[KNN] {len(token_agg)} tokens uniques. Top {top_n} "
                f"(alpha={rank_alpha}, k={rank_k}, min_max={min_max}) :")
            for token_id, info in ranked:
                word = self.model.tokenizer.decode([token_id])
                pct = (info["count"] * 100) / count_total if count_total else 0
                print(
                    f"  {token_id:>6d}  {word!r:<24}  "
                    f"final={info['final']:.3f}  max={info['max']:.3f}  "
                    f"count={info['count']:>3d} = {pct:.2f}%"
                )

        return ranked