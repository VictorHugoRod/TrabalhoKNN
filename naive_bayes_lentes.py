"""
Classificador Naive Bayes — conjunto Lentes de Contato
Suavização de Laplace (alpha = 1)
"""
from collections import defaultdict
import math

COLUNAS = ["idade", "diagnostico", "astigmatismo", "taxa lacrimal", "tipo de lente"]
DATA = [
    ["infantil", "miopia", "não", "reduzida", "nenhuma"],
    ["infantil", "miopia", "sim", "normal", "gelatinosa"],
    ["infantil", "hipermetropia", "não", "normal", "gelatinosa"],
    ["infantil", "hipermetropia", "sim", "normal", "dura"],
    ["adolescente", "miopia", "não", "reduzida", "gelatinosa"],
    ["adolescente", "miopia", "sim", "reduzida", "nenhuma"],
    ["adolescente", "miopia", "não", "normal", "dura"],
    ["adolescente", "hipermetropia", "não", "reduzida", "gelatinosa"],
    ["adolescente", "hipermetropia", "sim", "normal", "dura"],
    ["adulto", "miopia", "não", "normal", "gelatinosa"],
    ["adulto", "miopia", "sim", "normal", "dura"],
    ["adulto", "miopia", "sim", "normal", "gelatinosa"],
    ["adulto", "hipermetropia", "não", "reduzida", "nenhuma"],
    ["adulto", "hipermetropia", "sim", "normal", "gelatinosa"],
    ["adulto", "hipermetropia", "não", "normal", "gelatinosa"],
]

ALPHA = 1
FEATURE_INDICES = range(4)  # preditoras
CLASS_IDX = 4


def valores_unicos_por_coluna():
    vals = [set() for _ in range(5)]
    for row in DATA:
        for j, v in enumerate(row):
            vals[j].add(v)
    return [sorted(v, key=str) for v in vals]


def treinar():
    n = len(DATA)
    classes = sorted({row[CLASS_IDX] for row in DATA})
    n_classes = len(classes)
    valores_feat = valores_unicos_por_coluna()

    # P(Y): Laplace — (n_c + alpha) / (n + alpha * |Y|)
    count_y = defaultdict(int)
    for row in DATA:
        count_y[row[CLASS_IDX]] += 1
    p_y = {
        c: (count_y[c] + ALPHA) / (n + ALPHA * n_classes) for c in classes
    }

    # Contagens e P(X_j=v|Y=c) para cada atributo
    # P(x_j=v|c) = (count(c,v) + alpha) / (count(c) + alpha * |V_j|)
    counts_cond = []  # lista por feature j: dict (classe, valor) -> count
    p_cond = []

    for j in FEATURE_INDICES:
        V_j = len(valores_feat[j])
        cc = defaultdict(int)  # (c, v) -> count
        for row in DATA:
            c, v = row[CLASS_IDX], row[j]
            cc[(c, v)] += 1
        counts_cond.append(dict(cc))
        p_feat = {}
        for c in classes:
            for v in valores_feat[j]:
                num = cc.get((c, v), 0) + ALPHA
                den = count_y[c] + ALPHA * V_j
                p_feat[(c, v)] = num / den
        p_cond.append(p_feat)

    return {
        "n": n,
        "classes": classes,
        "n_classes": n_classes,
        "count_y": dict(count_y),
        "p_y": p_y,
        "valores_feat": valores_feat,
        "colunas_feat": COLUNAS[:4],
        "counts_cond": counts_cond,
        "p_cond": p_cond,
    }


def log_prob_instancia(modelo, row_feat, classe):
    """log P(classe) + sum_j log P(x_j|classe)"""
    lp = math.log(modelo["p_y"][classe])
    for j, v in enumerate(row_feat):
        lp += math.log(modelo["p_cond"][j][(classe, v)])
    return lp


def prever_normalizado(modelo, row_feat):
    classes = modelo["classes"]
    logs = [log_prob_instancia(modelo, row_feat, c) for c in classes]
    m = max(logs)
    exps = [math.exp(l - m) for l in logs]
    s = sum(exps)
    return {c: exps[i] / s for i, c in enumerate(classes)}


def imprimir_tabelas(modelo):
    print("=" * 70)
    print("1) CONTAGENS E PROBABILIDADES SUAVIZADAS (Laplace, alpha = 1)")
    print("=" * 70)
    print(f"\nTamanho do conjunto N = {modelo['n']}")
    print(f"Classes Y: {modelo['classes']}")
    print("\n--- Prior P(Y) — suavização Laplace ---")
    print("Fórmula: P(Y=c) = (n_c + alpha) / (N + alpha * |Y|)")
    for c in modelo["classes"]:
        nc = modelo["count_y"][c]
        print(f"  n({c}) = {nc}  ->  P({c}) = ({nc}+{ALPHA})/({modelo['n']}+{ALPHA}*{modelo['n_classes']}) = {modelo['p_y'][c]:.6f}")

    for j in FEATURE_INDICES:
        nome = modelo["colunas_feat"][j]
        vals = modelo["valores_feat"][j]
        Vj = len(vals)
        print(f"\n--- Atributo: {nome} (|V| = {Vj}) ---")
        print("Fórmula: P(x|Y=c) = (count(c,x) + alpha) / (n_c + alpha * |V|)")
        # tabela de contagens
        header = "valor".ljust(18) + "".join(str(c).ljust(14) for c in modelo["classes"])
        print("  Contagens n(c, valor):")
        print("  " + header)
        for v in vals:
            linha = str(v).ljust(18)
            for c in modelo["classes"]:
                cnt = modelo["counts_cond"][j].get((c, v), 0)
                linha += str(cnt).ljust(14)
            print("  " + linha)
        print("  Probabilidades suavizadas P(valor | Y=c):")
        print("  " + header)
        for v in vals:
            linha = str(v).ljust(18)
            for c in modelo["classes"]:
                p = modelo["p_cond"][j][(c, v)]
                linha += f"{p:.6f}".ljust(14)
            print("  " + linha)
    print()


def main():
    m = treinar()
    imprimir_tabelas(m)

    caso = ["infantil", "hipermetropia", "não", "reduzida"]
    print("=" * 70)
    print("2) PREVISÃO — caso de teste")
    print("=" * 70)
    print("  idade = infantil")
    print("  diagnostico = hipermetropia")
    print("  astigmatismo = não")
    print("  taxa lacrimal = reduzida")
    print()
    probs = prever_normalizado(m, caso)
    ordenado = sorted(probs.items(), key=lambda x: -x[1])
    print("  Probabilidades normalizadas (softmax sobre log-scores):")
    for classe, p in ordenado:
        print(f"    P(Y={classe} | x) = {p:.6f}  ({100*p:.2f}%)")
    print(f"\n  Classe prevista: {ordenado[0][0]}")
    print()
    # Detalhe: log-probabilidades não normalizadas
    print("  Log-probabilidades log P(Y) + sum log P(x_j|Y) (constante irrelevante):")
    for c in m["classes"]:
        print(f"    {c}: {log_prob_instancia(m, caso, c):.6f}")


if __name__ == "__main__":
    main()
