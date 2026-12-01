import torch
from torch import nn
from torch.nn import functional as F


class AtencionCausal(nn.Module):
    def __init__(self, dimension: int, cabezas: int, dropout: float):
        super().__init__()

        if dimension % cabezas != 0:
            raise ValueError("La dimensión debe ser divisible por las cabezas")

        self.cabezas = cabezas
        self.dropout = dropout
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.proyeccion = nn.Linear(dimension, dimension)
        self.dropout_salida = nn.Dropout(dropout)

    def forward(self, x):
        batch, longitud, dimension = x.shape

        # Separa las consultas (q), claves (k) y valores (v)
        qkv = self.qkv(x)
        qkv = qkv.view(batch, longitud, 3, self.cabezas, dimension // self.cabezas)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        atencion = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        atencion = atencion.transpose(1, 2).contiguous()
        atencion = atencion.view(batch, longitud, dimension)

        return self.dropout_salida(self.proyeccion(atencion))


class BloqueTransformer(nn.Module):
    def __init__(self, dimension: int, cabezas: int, dropout: float):
        super().__init__()

        self.norm_atencion = nn.LayerNorm(dimension)
        self.atencion = AtencionCausal(dimension, cabezas, dropout)

        self.norm_mlp = nn.LayerNorm(dimension)
        self.mlp = nn.Sequential(
            nn.Linear(dimension, 4 * dimension),
            nn.GELU(),
            nn.Linear(4 * dimension, dimension),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.atencion(self.norm_atencion(x))
        x = x + self.mlp(self.norm_mlp(x))
        return x


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        contexto: int = 256,
        dimension: int = 256,
        capas: int = 4,
        cabezas: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.contexto = contexto
        self.token_embedding = nn.Embedding(vocab_size, dimension)
        self.position_embedding = nn.Embedding(contexto, dimension)
        self.dropout = nn.Dropout(dropout)

        self.bloques = nn.Sequential(
            *[BloqueTransformer(dimension, cabezas, dropout) for _ in range(capas)]
        )

        self.norm_final = nn.LayerNorm(dimension)
        self.salida = nn.Linear(dimension, vocab_size, bias=False)

        self.apply(self._inicializar_pesos)

        # La entrada y la salida comparten la misma tabla de tokens.
        self.salida.weight = self.token_embedding.weight

    @staticmethod
    def _inicializar_pesos(modulo):
        if isinstance(modulo, (nn.Linear, nn.Embedding)):
            nn.init.normal_(modulo.weight, mean=0.0, std=0.02)
            if isinstance(modulo, nn.Linear) and modulo.bias is not None:
                nn.init.zeros_(modulo.bias)

    def forward(self, idx, targets=None):
        batch, longitud = idx.shape

        if longitud > self.contexto:
            raise ValueError(
                f"Recibí {longitud} tokens, pero el máximo es {self.contexto}"
            )

        posiciones = torch.arange(longitud, device=idx.device)

        x = self.token_embedding(idx)
        x = x + self.position_embedding(posiciones)
        x = self.dropout(x)

        x = self.bloques(x)
        x = self.norm_final(x)
        logits = self.salida(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss
