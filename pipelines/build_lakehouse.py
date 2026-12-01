from pathlib import Path
import json
import yaml
import pandas as pd
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
GUIAS_DIR = BASE_DIR / "guias"
BRONZE_DIR = BASE_DIR / "data_lake" / "bronze"
SILVER_DIR = BASE_DIR / "data_lake" / "silver"
GOLD_DIR = BASE_DIR / "data_lake" / "gold"
DB_PATH = BASE_DIR / "old_mens.duckdb"

# Preços unitários de referência (R$) para a V1 do pipeline
PRECOS_REFERENCIA = [
    {"sku": "MAT-HID-001", "preco_unitario_brl": 6.50, "fonte_preco": "referencia_v1"},
    {"sku": "MAT-HID-002", "preco_unitario_brl": 8.90, "fonte_preco": "referencia_v1"},
    {"sku": "MAT-HID-003", "preco_unitario_brl": 24.90, "fonte_preco": "referencia_v1"},
    {"sku": "MAT-ELE-001", "preco_unitario_brl": 9.80, "fonte_preco": "referencia_v1"},
    {"sku": "MAT-ELE-002", "preco_unitario_brl": 11.50, "fonte_preco": "referencia_v1"},
]


def garantir_pastas() -> None:
    for pasta in [BRONZE_DIR, SILVER_DIR, GOLD_DIR]:
        pasta.mkdir(parents=True, exist_ok=True)


def extrair_guias_yaml() -> tuple[list[dict], list[dict]]:
    arquivos = sorted(GUIAS_DIR.glob("*.yaml"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo .yaml encontrado em {GUIAS_DIR}")

    guias_rows = []
    materiais_rows = []

    for arq in arquivos:
        with open(arq, "r", encoding="utf-8") as f:
            conteudo = yaml.safe_load(f)

        # Validação simples de governança de dados
        for campo in ["id_guia", "titulo", "categoria", "custo_mao_obra_referencia_brl", "passos"]:
            if campo not in conteudo or conteudo[campo] in (None, ""):
                raise ValueError(f"Campo obrigatório '{campo}' ausente em {arq.name}")

        guias_rows.append({
            "id_guia": conteudo["id_guia"],
            "titulo": conteudo["titulo"],
            "subtitulo": conteudo.get("subtitulo", ""),
            "categoria": conteudo["categoria"],
            "dificuldade": conteudo.get("dificuldade", "Média"),
            "tempo_estimado_min": int(conteudo.get("tempo_estimado_min", 30)),
            "custo_mao_obra_referencia_brl": float(conteudo["custo_mao_obra_referencia_brl"]),
            "aviso_mestre": conteudo.get("aviso_mestre", ""),
            "qtd_passos": len(conteudo.get("passos", [])),
            "passos_json": json.dumps(conteudo.get("passos", []), ensure_ascii=False),
            "ferramentas_json": json.dumps(conteudo.get("ferramentas", []), ensure_ascii=False),
            "arquivo_origem": arq.name,
        })

        for mat in conteudo.get("materiais", []):
            materiais_rows.append({
                "id_guia": conteudo["id_guia"],
                "sku": mat["sku"],
                "material_nome": mat["nome"],
                "quantidade": float(mat.get("quantidade", 1)),
                "unidade": mat.get("unidade", "un"),
            })

    return guias_rows, materiais_rows


def rodar_pipeline() -> None:
    garantir_pastas()
    guias_rows, materiais_rows = extrair_guias_yaml()

    df_guias_raw = pd.DataFrame(guias_rows)
    df_materiais_raw = pd.DataFrame(materiais_rows)
    df_precos_raw = pd.DataFrame(PRECOS_REFERENCIA)

    # BRONZE: dados brutos em Parquet
    df_guias_raw.to_parquet(BRONZE_DIR / "guias_raw.parquet", index=False)
    df_materiais_raw.to_parquet(BRONZE_DIR / "materiais_guia_raw.parquet", index=False)
    df_precos_raw.to_parquet(BRONZE_DIR / "precos_materiais_raw.parquet", index=False)

    # SILVER: padronização e limpeza
    df_guias_silver = df_guias_raw.copy()
    df_guias_silver["categoria"] = df_guias_silver["categoria"].str.strip().str.title()

    df_materiais_silver = df_materiais_raw.merge(
        df_precos_raw, on="sku", how="left"
    )
    df_materiais_silver["preco_unitario_brl"] = df_materiais_silver["preco_unitario_brl"].fillna(0.0)
    df_materiais_silver["custo_item_brl"] = (
        df_materiais_silver["quantidade"] * df_materiais_silver["preco_unitario_brl"]
    ).round(2)

    df_guias_silver.to_parquet(SILVER_DIR / "guias_silver.parquet", index=False)
    df_materiais_silver.to_parquet(SILVER_DIR / "materiais_custo_silver.parquet", index=False)

    # GOLD: tabela analítica de economia por guia
    custo_por_guia = (
        df_materiais_silver.groupby("id_guia", as_index=False)["custo_item_brl"]
        .sum()
        .rename(columns={"custo_item_brl": "custo_materiais_brl"})
    )

    df_gold = df_guias_silver.merge(custo_por_guia, on="id_guia", how="left")
    df_gold["custo_materiais_brl"] = df_gold["custo_materiais_brl"].fillna(0.0).round(2)
    df_gold["economia_estimada_brl"] = (
        df_gold["custo_mao_obra_referencia_brl"] - df_gold["custo_materiais_brl"]
    ).round(2)
    df_gold["economia_por_hora_brl"] = (
        (df_gold["economia_estimada_brl"] / df_gold["tempo_estimado_min"].clip(lower=1)) * 60
    ).round(2)

    df_gold.to_parquet(GOLD_DIR / "mart_economia_reparos.parquet", index=False)

    # Grava também no DuckDB local para consultas SQL rápidas
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("CREATE OR REPLACE TABLE mart_economia_reparos AS SELECT * FROM df_gold")
        con.execute("CREATE OR REPLACE TABLE materiais_custo_silver AS SELECT * FROM df_materiais_silver")

    print("Pipeline Old Men's executado com sucesso!")
    print(df_gold[["id_guia", "titulo", "custo_materiais_brl", "custo_mao_obra_referencia_brl", "economia_estimada_brl"]])


if __name__ == "__main__":
    rodar_pipeline()