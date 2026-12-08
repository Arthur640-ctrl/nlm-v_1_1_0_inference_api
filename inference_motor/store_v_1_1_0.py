import numpy as np
import torch
import os
import json

class SequenceStore:
    """Imite list[Sequence] mais stocké sur disque (mmap)."""

    def __init__(self, path, number_context, context_vector_dim, ctx_length, padding_token_id=1):
        self.path = path
        self.number_context = number_context
        self.context_vector_dim = context_vector_dim
        self.ctx_length = ctx_length
        self.padding_token_id = padding_token_id

        os.makedirs(path, exist_ok=True)
        self._N = 0
        self._vectors = None
        self._next_tokens = None
        self._tokens = None
        self._real_lens = None

        # Charge le catalogue s'il existe
        meta_path = os.path.join(path, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self._N = json.load(f)["N"]

        self._open_mmaps()

    def _open_mmaps(self):
        if self._N == 0:
            return
        p = self.path
        self._vectors = np.memmap(
            os.path.join(p, "vectors.bin"), dtype=np.float16, mode='r',
            shape=(self._N, self.number_context, self.context_vector_dim))
        self._next_tokens = np.memmap(
            os.path.join(p, "next_tokens.bin"), dtype=np.int32, mode='r',
            shape=(self._N,))
        self._tokens = np.memmap(
            os.path.join(p, "tokens.bin"), dtype=np.int16, mode='r',
            shape=(self._N, self.ctx_length))
        self._real_lens = np.memmap(
            os.path.join(p, "real_lens.bin"), dtype=np.int16, mode='r',
            shape=(self._N,))

    def append(self, sequences):
        """Ajoute une liste de Sequence au store (append binaire)."""
        if not sequences:
            return

        n = len(sequences)

        # Prépare les arrays numpy
        vectors = np.stack([
            s.sequence_vectors.detach().cpu().numpy().astype(np.float16)
            for s in sequences
        ])
        next_tokens = np.array([s.next_token for s in sequences], dtype=np.int32)

        tokens_list = []
        real_lens = []
        for s in sequences:
            seq = list(s.sequence)
            if len(seq) > self.ctx_length:
                seq = seq[-self.ctx_length:]
            if len(seq) < self.ctx_length:
                seq = [self.padding_token_id] * (self.ctx_length - len(seq)) + seq
            tokens_list.append(seq)
            real_lens.append(sum(1 for t in seq if t != self.padding_token_id))

        tokens_arr = np.array(tokens_list, dtype=np.int16)
        real_lens_arr = np.array(real_lens, dtype=np.int16)

        # Append binaire (rapide, atomique-ish)
        with open(os.path.join(self.path, "vectors.bin"), "ab") as f:
            f.write(vectors.tobytes())
        with open(os.path.join(self.path, "next_tokens.bin"), "ab") as f:
            f.write(next_tokens.tobytes())
        with open(os.path.join(self.path, "tokens.bin"), "ab") as f:
            f.write(tokens_arr.tobytes())
        with open(os.path.join(self.path, "real_lens.bin"), "ab") as f:
            f.write(real_lens_arr.tobytes())

        # Met à jour le catalogue
        self._N += n
        with open(os.path.join(self.path, "meta.json"), "w") as f:
            json.dump({"N": self._N}, f)

        self._open_mmaps()

    def __len__(self):
        return self._N

    def __getitem__(self, idx):
        from inference_motor.knn_v_1_1_0 import Sequence

        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._N))]

        vec = torch.from_numpy(self._vectors[idx].astype(np.float32))
        next_tok = int(self._next_tokens[idx])
        real_len = int(self._real_lens[idx])

        if real_len > 0:
            tokens = self._tokens[idx, -real_len:].astype(np.int64).tolist()
        else:
            tokens = []

        return Sequence(sequence=tokens, next_token=next_tok, sequence_vectors=vec)

    def __iter__(self):
        for i in range(self._N):
            yield self[i]