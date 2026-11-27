"""Detector parameters (frozen dataclass), loadable from a .toml file (params/*.toml).

Defaults: the parameter block of A* (run_bahia/DetectorNBHF_todos_passe_bande.m),
written as in Octave. t_detect is declared in A but never used, so it is not here.

tomllib n'existe qu'à partir de Python 3.11 : sinon on lit le fichier avec un petit
parseur "cle = nombre" (suffisant pour les fichiers de paramètres, plats).
"""
from dataclasses import dataclass


def _loadToml(path):
    try:
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f)
    except ImportError:
        pass
    values = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("["):
                continue
            if "=" not in line:
                raise ValueError("%s:%d : ligne illisible" % (path, n))
            key, value = (s.strip() for s in line.split("=", 1))
            try:
                values[key] = int(value.replace("_", ""))
            except ValueError:
                values[key] = float(value.replace("_", ""))
    return values


@dataclass(frozen=True)
class Parameters:
    coefUmbral: float = 9
    seuil: float = 0.4
    fcutLow: float = 100000
    fcutHigh: float = 180000
    f1clic: float = 120000
    f2clic: float = 140000
    f1: float = 30000
    f2: float = 90000
    tMinimo: float = 1 / 1000
    chunkDuration: float = 29.99
    tFusion: float = 5 / 10000

    @classmethod
    def fromToml(cls, path):
        return cls(**_loadToml(path))
