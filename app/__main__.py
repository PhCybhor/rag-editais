import argparse
from pathlib import Path

from app.models import RetrievalMode


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Cria a extensão pgvector e as tabelas.")

    ingest = sub.add_parser("ingest", help="Ingere um markdown de edital.")
    ingest.add_argument("path")
    ingest.add_argument("--title", default=None)

    evaluate = sub.add_parser("eval", help="Roda recall dos modos ou o juiz Ragas.")
    evaluate.add_argument("suite", choices=["retrieval", "ragas"])
    evaluate.add_argument("--mode", default=RetrievalMode.hybrid_rerank.value)
    evaluate.add_argument("--report", default=None)

    serve = sub.add_parser("serve", help="Sobe a API.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "init-db":
        _init_db()
    elif args.command == "ingest":
        _ingest(Path(args.path), args.title)
    elif args.command == "eval":
        _eval(args.suite, args.mode, args.report)
    elif args.command == "serve":
        _serve(args.host, args.port)


def _init_db() -> None:
    from app.db import init_db

    init_db()
    print("schema aplicado")


def _ingest(path: Path, title: str | None) -> None:
    from app.pipeline import get_pipeline

    text = path.read_text(encoding="utf-8")
    result = get_pipeline().ingest_text(title or path.stem, path.as_posix(), text)
    print(f"documento {result['document_id']} com {result['chunks']} trechos")


def _eval(suite: str, mode_name: str, report: str | None) -> None:
    from app.pipeline import get_pipeline

    pipeline = get_pipeline()
    if suite == "retrieval":
        from app.evals.retrieval_eval import evaluate_retrieval, render_markdown, write_report

        def search_by_mode(mode, question):
            return pipeline.search(question, mode)

        payload = evaluate_retrieval(search_by_mode)
        print(render_markdown(payload))
        destination = Path(report or "reports/retrieval-latest.json")
        write_report(payload, destination)
        print(f"relatório em {destination}")
        return

    mode = RetrievalMode(mode_name)
    from app.evals.ragas_eval import run_ragas, write_report

    payload = run_ragas(pipeline, mode)
    summary = payload["summary"]
    print(
        "faithfulness {faith} | answer relevancy {rel} | menções {mention} | abstenção {abstain}".format(
            faith=_fmt(summary["faithfulness_grounded_mean"]),
            rel=_fmt(summary["answer_relevancy_grounded_mean"]),
            mention=_fmt(summary["mention_rate_grounded"]),
            abstain=_fmt(summary["abstention_accuracy"]),
        )
    )
    destination = Path(report or "reports/ragas-latest.json")
    write_report(payload, destination)
    print(f"relatório em {destination}")


def _serve(host: str, port: int) -> None:
    import uvicorn

    uvicorn.run("app.main:app", host=host, port=port)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/d"
    return f"{value:.3f}"


if __name__ == "__main__":
    main()
