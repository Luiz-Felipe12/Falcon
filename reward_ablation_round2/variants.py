"""Canonical round-two variant registry."""

VARIANTS = {
    "V0": {"description": "Recompensa original com normalizacao adaptativa."},
    "V1": {"description": "Remove o termo linear de acuracia."},
    "V2": {"description": "Somente o termo de acuracia."},
    "V3a": {"description": "Remove o termo de aproximacao ao alvo."},
    "V5": {"description": "Selecao uniforme, sem atualizacao EXP3."},
    "V6b": {"description": "Sigmoid monotona da recompensa bruta."},
    "V7b": {"description": "Normalizacao afim fixa usando R."}
}


def variant_names():
    return list(VARIANTS)
