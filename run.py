"""Punto de entrada local para levantar la aplicación web con un solo comando."""

import os
import uvicorn


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    print(f"Iniciando '¿Te Mata o Te lo Comes?' en http://127.0.0.1:{port}")
    uvicorn.run("app.main:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
