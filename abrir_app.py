"""Abre la aplicación de escritorio.

Se puede ejecutar con el botón ▶ de VS Code o con:  python abrir_app.py
(equivale a  python -m app.main  desde esta carpeta).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    main()
