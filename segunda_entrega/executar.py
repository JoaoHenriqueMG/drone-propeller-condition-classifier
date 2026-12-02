"""Reproduz a segunda entrega a partir da tabela distribuída ou do DronePropB v1."""
import argparse
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parent/"src"


def etapa(script, *argumentos):
    subprocess.run([sys.executable, str(SRC/script), *map(str, argumentos)], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dados", type=Path, help="ZIP original ou pasta com os 111 registros .mat")
    cli.add_argument("--comparar-janelas", action="store_true", help="Repetir o estudo exploratório de cinco durações")
    args = cli.parse_args()
    if args.comparar_janelas and not args.dados:
        cli.error("--comparar-janelas requer --dados")
    if args.dados:
        etapa("extrair.py", args.dados)
    etapa("avaliar.py")
    etapa("figuras.py", *([args.dados] if args.dados else []))
    if args.comparar_janelas:
        etapa("comparar_janelas.py", args.dados)
