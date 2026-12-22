"""Lexical safety check for semantic cache hits.

Sentence embeddings put "erro ERR-5042" and "erro ERR-5048" at 0.99 cosine similarity, above any
usable cache threshold, although their answers have nothing in common. Before reusing a cached
entry we compare both queries and refuse the hit when they differ in a term that changes the
answer. The check is deliberately strict: a wrong refusal costs one cache miss, while a wrong
acceptance returns a wrong answer.
"""

import re

from app.text import normalize_text


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_WORD_RE = re.compile(r"\w+")
_SHORT_TERM_LENGTH = 3
_MIN_STEM_LENGTH = 4
# Embedding models truncate long inputs (MiniLM at 128 tokens), so similarity says nothing about
# how a long query ends. Past this size only the same text counts as the same question.
_MAX_COMPARABLE_LENGTH = 300

# Short words that carry no meaning of their own. Any other short word is treated as an acronym
# or unit (RPO, CLT, dia, mes), because swapping one usually changes the question.
_STOPWORDS = _words(
    "a o as os um uma uns de da do das dos em na no nas nos ao aos e ou que se por pra com "
    "eu me meu seu sua ja eh sao ser tem ha la ai diz "
    "an the of in on at to for and or is are be do my i it how who why"
)

# Longer words that flip or narrow a question on their own.
_CONTRAST_TERMS = _words(
    "nunca jamais exceto salvo apenas somente mais menos maior menor antes depois acima abaixo "
    "dentro fora superior inferior minimo maximo primeiro primeira ultimo ultima inicio final "
    "novo nova antigo antiga interno interna externo externa entrada saida leitura escrita "
    "parcial total bruto liquido credito debito gratuito pago temporario permanente "
    "abrir fechar iniciar encerrar criar remover excluir aprovar rejeitar aprovado recusado "
    "aumentar reduzir diminuir comprar vender importar exportar conceder liberar revogar "
    "permitido proibido obrigatorio opcional maternidade paternidade producao homologacao "
    "mensal anual diario semanal "
    "never except only more less before after above below first last internal external"
)


def changes_meaning(left: str, right: str) -> bool:
    """Tell whether two similar queries differ in a term that likely changes the answer."""
    if max(len(left), len(right)) > _MAX_COMPARABLE_LENGTH:
        return normalize_text(left) != normalize_text(right)

    left_tokens, left_critical = _analyze(left)
    right_tokens, right_critical = _analyze(right)

    # Order matters too: "de USD para BRL" is not "de BRL para USD".
    critical = left_critical | right_critical
    if [t for t in left_tokens if t in critical] != [t for t in right_tokens if t in critical]:
        return True

    only_left = set(left_tokens) - set(right_tokens)
    only_right = set(right_tokens) - set(left_tokens)
    return any(_is_prefixed_variant(a, b) for a in only_left for b in only_right)


def _analyze(query: str) -> tuple[list[str], set[str]]:
    """Return the normalized tokens and the subset that must match exactly."""
    tokens: list[str] = []
    critical: set[str] = set()
    for position, word in enumerate(_WORD_RE.findall(query)):
        token = normalize_text(word)
        tokens.append(token)
        looks_like_name = word[1:] != word[1:].lower() or (position > 0 and word[0].isupper())
        is_short_term = len(token) <= _SHORT_TERM_LENGTH and token not in _STOPWORDS
        has_digit = any(char.isdigit() for char in token)
        if looks_like_name or is_short_term or has_digit or token in _CONTRAST_TERMS:
            critical.add(token)
    return tokens, critical


def _is_prefixed_variant(left: str, right: str) -> bool:
    """Match pairs such as nacional/internacional, ativar/desativar and correto/incorreto."""
    shorter, longer = sorted((left, right), key=len)
    return len(shorter) >= _MIN_STEM_LENGTH and longer.endswith(shorter)
