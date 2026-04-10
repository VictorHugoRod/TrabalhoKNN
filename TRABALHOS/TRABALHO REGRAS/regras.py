import pandas as pd

COLUNAS = ["age", "spectacle prescription", "astigmatism", "tear production rate", "recommended lenses"]

DATA = [
    ["young", "myope", "no", "reduced", "none"],
    ["young", "myope", "no", "normal", "soft"],
    ["young", "myope", "yes", "reduced", "none"],
    ["young", "myope", "yes", "normal", "hard"],
    ["young", "hypermetrope", "no", "reduced", "none"],
    ["young", "hypermetrope", "no", "normal", "soft"],
    ["young", "hypermetrope", "yes", "reduced", "none"],
    ["young", "hypermetrope", "yes", "normal", "hard"],
    ["pre-presbyopic", "myope", "no", "reduced", "none"],
    ["pre-presbyopic", "myope", "no", "normal", "soft"],
    ["pre-presbyopic", "myope", "yes", "reduced", "none"],
    ["pre-presbyopic", "myope", "yes", "normal", "hard"],
    ["pre-presbyopic", "hypermetrope", "no", "reduced", "none"],
    ["pre-presbyopic", "hypermetrope", "no", "normal", "soft"],
    ["pre-presbyopic", "hypermetrope", "yes", "reduced", "none"],
    ["pre-presbyopic", "hypermetrope", "yes", "normal", "hard"],
    ["presbyopic", "myope", "no", "reduced", "none"],
    ["presbyopic", "myope", "no", "normal", "none"],
    ["presbyopic", "myope", "yes", "reduced", "none"],
    ["presbyopic", "myope", "yes", "normal", "hard"],
    ["presbyopic", "hypermetrope", "no", "reduced", "none"],
    ["presbyopic", "hypermetrope", "no", "normal", "soft"],
    ["presbyopic", "hypermetrope", "yes", "reduced", "none"],
    ["presbyopic", "hypermetrope", "yes", "normal", "none"],
]

FEATURE_COLS = ["age", "spectacle prescription", "astigmatism", "tear production rate"]
TARGET_COL = "recommended lenses"


def gerar_regra(data, classe_alvo, atributos_usados):
    condicoes = []
    dados_atuais = data.copy()
    
    while True:
        if len(dados_atuais) == 0:
            return None
            
        classes = dados_atuais[TARGET_COL].value_counts()
        
        if len(classes) == 1 and classes.index[0] == classe_alvo:
            break
            
        if classe_alvo not in classes:
            return None
        
        melhor_cond = None
        melhor_acc = -1
        
        for attr in FEATURE_COLS:
            if attr in atributos_usados:
                continue
            for valor in dados_atuais[attr].unique():
                filtrado = dados_atuais[dados_atuais[attr] == valor]
                if len(filtrado) == 0:
                    continue
                corretos = len(filtrado[filtrado[TARGET_COL] == classe_alvo])
                acc = corretos / len(filtrado)
                if acc > melhor_acc:
                    melhor_acc = acc
                    melhor_cond = (attr, valor)
        
        if melhor_cond is None:
            break
            
        condicoes.append(melhor_cond)
        atributos_usados.add(melhor_cond[0])
        dados_atuais = dados_atuais[dados_atuais[melhor_cond[0]] == melhor_cond[1]]
    
    return condicoes


def remover_cobertos(data, regra, classe):
    mascara = pd.Series([True] * len(data), index=data.index)
    for attr, valor in regra:
        mascara = mascara & (data[attr] == valor)
    indices = data[mascara & (data[TARGET_COL] == classe)].index
    return data.drop(indices)


def prism(df):
    regras = []
    classes = df[TARGET_COL].unique()
    
    for classe in classes:
        dados_restantes = df.copy()
        while len(dados_restantes[dados_restantes[TARGET_COL] == classe]) > 0:
            atributos_usados = set()
            regra = gerar_regra(dados_restantes, classe, atributos_usados)
            if regra is None:
                break
            regras.append((regra, classe))
            dados_restantes = remover_cobertos(dados_restantes, regra, classe)
    
    return regras


def prever(regras, instancia):
    for regra, classe in regras:
        match = True
        for attr, valor in regra:
            if instancia[attr] != valor:
                match = False
                break
        if match:
            return classe
    return "desconhecido"


def main():
    df = pd.DataFrame(DATA, columns=COLUNAS)
    
    print("Dataset:")
    print(df)
    print(f"\nTotal: {len(df)} exemplos")
    print(f"\nDistribuicao: {df[TARGET_COL].value_counts().to_dict()}")
    
    regras = prism(df)
    
    print("\n" + "="*60)
    print("REGRAS GERADAS")
    print("="*60)
    for i, (regra, classe) in enumerate(regras, 1):
        conds = " AND ".join([f"{a} = {v}" for a, v in regra])
        print(f"\nR{i}: IF {conds}")
        print(f"    THEN {TARGET_COL} = {classe}")
    
    print("\n" + "="*60)
    print("TESTE")
    print("="*60)
    
    teste = {"age": "young", "spectacle prescription": "myope", "astigmatism": "no", "tear production rate": "reduced"}
    pred = prever(regras, teste)
    print(f"\nPaciente: {teste}")
    print(f"Predicao: {TARGET_COL} = {pred}")
    
    acertos = 0
    for _, row in df.iterrows():
        inst = row[FEATURE_COLS].to_dict()
        if prever(regras, inst) == row[TARGET_COL]:
            acertos += 1
    
    print(f"\nAcuracia: {acertos}/{len(df)} = {acertos/len(df)*100:.1f}%")


if __name__ == "__main__":
    main()
