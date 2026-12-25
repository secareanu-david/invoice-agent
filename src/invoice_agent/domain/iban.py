"""IBAN check digits (ISO 7064, mod 97-10)."""


def is_valid_iban(iban: str) -> bool:
    """Catch typos and misreads. A fraudster's IBAN is also valid, so this proves nothing more."""
    compact = iban.replace(" ", "").upper()
    if not (15 <= len(compact) <= 34 and compact.isascii() and compact.isalnum()):
        return False
    rearranged = compact[4:] + compact[:4]
    return int("".join(str(int(char, 36)) for char in rearranged)) % 97 == 1
