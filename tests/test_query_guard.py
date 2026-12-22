import pytest

from app.query_guard import changes_meaning


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("como resolver o erro ERR-5042", "como resolver o erro ERR-5048"),
        ("detalhes da CVE-2025-8841", "detalhes da CVE-2025-7712"),
        ("reembolso de viagem nacional", "reembolso de viagem internacional"),
        ("férias de colaborador CLT", "férias de colaborador PJ"),
        ("SLA do plano Pro", "SLA do plano Starter"),
        ("acesso à VPN com MFA", "acesso à VPN sem MFA"),
        ("qual o RPO do banco", "qual o RTO do banco"),
        ("prazo mínimo de aviso", "prazo máximo de aviso"),
        ("como ativar o acesso", "como desativar o acesso"),
        ("converter de USD para BRL", "converter de BRL para USD"),
        ("isso é permitido?", "isso não é permitido?"),
        ("reembolso em até 7 dias", "reembolso em até 30 dias"),
    ],
)
def test_queries_with_different_answers(left: str, right: str) -> None:
    assert changes_meaning(left, right)
    assert changes_meaning(right, left)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Como pedir férias?", "como solicitar ferias"),
        ("Qual é o prazo do reembolso?", "qual o prazo para reembolso"),
        ("O que significa o erro ERR-5048?", "o que é o erro err-5048"),
        ("esqueci minha senha, o que faço", "perdi minha senha, o que fazer"),
    ],
)
def test_rewordings_of_the_same_question(left: str, right: str) -> None:
    assert not changes_meaning(left, right)


def test_long_queries_only_match_the_same_text() -> None:
    # Both would get the same embedding, since the model ignores the end of a long input.
    prefix = "considere o seguinte contexto do atendimento " * 10

    assert changes_meaning(prefix + "como cancelar", prefix + "como renovar")
    assert not changes_meaning(prefix + "Como cancelar", prefix + "como cancelar")
