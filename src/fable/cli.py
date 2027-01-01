"""Command line entry points for preparation, training and evaluation."""

import argparse
import json
import logging
from pathlib import Path


def main() -> None:
    """Run a Fable command."""
    parser = argparse.ArgumentParser(prog="fable")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--task", choices=["support", "relevance", "all"], default="all")
    prepare.add_argument("--data", type=Path, default=Path("data/splits"))
    prepare.add_argument("--seed", type=int, default=42)
    fact = commands.add_parser("prepare-fact")
    fact.add_argument("--data", type=Path, default=Path("data/fever_splits"))
    fact_rel = commands.add_parser("prepare-fact-relevance")
    fact_rel.add_argument("--data", type=Path, default=Path("data/fever_splits"))
    fact_rel.add_argument("--seed", type=int, default=42)
    audit = commands.add_parser("audit-data")
    audit.add_argument("--task", choices=["support", "relevance"], required=True)
    audit.add_argument("--data", type=Path, default=Path("data/splits"))
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--training-limit", type=int)
    audit.add_argument("--seed", type=int, default=42)
    pipeline_eval = commands.add_parser("evaluate-pipeline")
    pipeline_eval.add_argument("--support", type=Path, required=True)
    pipeline_eval.add_argument("--relevance", type=Path, required=True)
    pipeline_eval.add_argument("--data", type=Path, required=True)
    pipeline_eval.add_argument("--count", type=int, default=200)
    pipeline_eval.add_argument("--output", type=Path, required=True)
    pipeline_eval.add_argument("--config", type=Path)
    pipeline_tune = commands.add_parser("tune-pipeline")
    pipeline_tune.add_argument("--support", type=Path, required=True)
    pipeline_tune.add_argument("--relevance", type=Path, required=True)
    pipeline_tune.add_argument("--data", type=Path, required=True)
    pipeline_tune.add_argument("--count", type=int, default=200)
    pipeline_tune.add_argument("--output", type=Path, required=True)
    pipeline_tune.add_argument("--config-output", type=Path, required=True)
    training = commands.add_parser("train")
    training.add_argument("--task", choices=["support", "relevance"], required=True)
    training.add_argument("--data", type=Path, default=Path("data/splits"))
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--config", type=Path, default=Path("config/training.json"))
    training.add_argument("--limit", type=int)
    training.add_argument("--model")
    training.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--task", choices=["support", "relevance"], required=True)
    evaluation.add_argument("--model", type=Path, required=True)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--limit", type=int)
    evaluation.add_argument("--predictions", type=Path, help="Save probabilities for comparison")
    evaluation.add_argument("--group-claims", action="store_true", help="Also score claim groups")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--model", type=Path, required=True)
    bench.add_argument("--data", type=Path, required=True)
    bench.add_argument("--count", type=int, default=100)
    bench.add_argument("--batch-size", type=int, default=16)
    bench.add_argument("--device", default="cpu")
    export_parser = commands.add_parser("export")
    export_parser.add_argument("--model", type=Path, required=True)
    export_parser.add_argument("--output", type=Path, required=True)
    export_parser.add_argument("--quantize", action="store_true")
    runtime = commands.add_parser("compare-onnx")
    runtime.add_argument("--task", choices=["support", "relevance"], required=True)
    runtime.add_argument("--model", type=Path, required=True)
    runtime.add_argument("--onnx", type=Path, required=True)
    runtime.add_argument("--data", type=Path, required=True)
    runtime.add_argument("--output", type=Path, required=True)
    runtime.add_argument("--count", type=int, default=100)
    quality = commands.add_parser("train-quality")
    quality.add_argument("--data", type=Path, required=True)
    quality.add_argument("--output", type=Path, required=True)
    quality_eval = commands.add_parser("evaluate-quality")
    quality_eval.add_argument("--model", type=Path, required=True)
    quality_eval.add_argument("--data", type=Path, required=True)
    comparison = commands.add_parser("compare")
    comparison.add_argument("--task", choices=["support", "relevance"], required=True)
    comparison.add_argument("--model", type=Path, required=True)
    comparison.add_argument("--data", type=Path, default=Path("data/splits"))
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--predictions", type=Path, help="Reuse matching test predictions")
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--task", choices=["support", "relevance"], required=True)
    calibration.add_argument("--model", type=Path, required=True)
    calibration.add_argument("--validation", type=Path, required=True)
    calibration.add_argument("--limit", type=int)
    tracking = commands.add_parser("track-report")
    tracking.add_argument("--model", type=Path, required=True)
    ranking = commands.add_parser("rank")
    ranking.add_argument("--model", type=Path, required=True)
    ranking.add_argument("--data", type=Path, default=Path("data/splits"))
    ranking.add_argument("--output", type=Path, required=True)
    ranking.add_argument("--embedding-model", help="Local sentence encoder for cosine baseline")
    pipeline = commands.add_parser("evaluate-annotations")
    pipeline.add_argument("--data", type=Path, required=True)
    weights = commands.add_parser("compare-weights")
    weights.add_argument("--data", type=Path, required=True)
    fever = commands.add_parser("prepare-fever")
    fever.add_argument("--claims", type=Path, required=True)
    fever.add_argument("--wiki", type=Path, required=True)
    fever.add_argument("--output", type=Path, required=True)
    climate = commands.add_parser("prepare-climate")
    climate.add_argument("--data", type=Path, default=Path("data/splits"))
    climate.add_argument("--revision")
    demo = commands.add_parser("demo")
    demo.add_argument("--model", type=Path, required=True)
    demo.add_argument("--relevance", type=Path, help="Override the adjacent relevance checkpoint")
    demo.add_argument("--scoring", type=Path, help="Load a scoring configuration")
    demo.add_argument("--input", type=Path, required=True)
    demo.add_argument("--groq", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "prepare-fact-relevance":
        from fable.fact_data import prepare_fact_relevance

        prepare_fact_relevance(args.data, args.seed)
        return
    if args.command == "tune-pipeline":
        from fable.fact_pipeline import tune_fact_pipeline

        result = tune_fact_pipeline(args.support, args.relevance, args.data, args.count)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.config_output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        args.config_output.write_text(
            json.dumps(result["best"]["config"], indent=2), encoding="utf-8"
        )
        return
    if args.command == "evaluate-pipeline":
        from fable.fact_pipeline import evaluate_fact_pipeline
        from fable.settings import ScoringConfig

        pipeline_config = ScoringConfig.from_file(args.config) if args.config else None
        result = evaluate_fact_pipeline(
            args.support, args.relevance, args.data, args.count, pipeline_config
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    if args.command == "prepare-fact":
        from fable.fact_data import prepare_fact

        prepare_fact(args.data)
        return
    if args.command == "audit-data":
        from fable.audit import audit_data

        result = audit_data(args.task, args.data, args.training_limit, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    if args.command == "prepare":
        from fable.data import prepare_relevance, prepare_support

        if args.task in ("support", "all"):
            prepare_support(args.data, args.seed)
        if args.task in ("relevance", "all"):
            prepare_relevance(args.data, args.seed)
        return
    if args.command == "train":
        from fable.settings import TrainingConfig, read_config
        from fable.training import train

        config = read_config(args.config)
        if args.model:
            config["model_name"] = args.model
        config = TrainingConfig.model_validate(config).model_dump()
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.mlflow:
            import mlflow

            from fable.tracking import log_report

            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            with mlflow.start_run():
                mlflow.log_params(config)
                report = train(args.task, args.data, args.output, config, args.limit)
                log_report(args.output, report)
        else:
            report = train(args.task, args.data, args.output, config, args.limit)
        print(json.dumps({"duration_seconds": report["duration_seconds"]}))
    elif args.command == "evaluate":
        from fable.experiments import evaluate

        print(
            json.dumps(
                evaluate(
                    args.task,
                    args.model,
                    args.data,
                    args.output,
                    args.limit,
                    args.predictions,
                    args.group_claims,
                ),
                indent=2,
            )
        )
    elif args.command == "benchmark":
        from fable.experiments import benchmark

        print(
            json.dumps(
                benchmark(args.model, args.data, args.count, args.batch_size, args.device), indent=2
            )
        )
    elif args.command == "export":
        from fable.optimization import export

        export(args.model, args.output, args.quantize)
    elif args.command == "compare-onnx":
        from fable.optimization import compare_onnx

        runtime_result = compare_onnx(args.task, args.model, args.onnx, args.data, args.count)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(runtime_result, indent=2), encoding="utf-8")
    elif args.command == "train-quality":
        from fable.quality import train_quality

        train_quality(args.data, args.output)
    elif args.command == "evaluate-quality":
        from fable.quality import evaluate_quality

        print(json.dumps(evaluate_quality(args.model, args.data), indent=2))
    elif args.command == "compare":
        from fable.comparison import compare

        result = compare(args.task, args.model, args.data, args.predictions)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.command == "calibrate":
        from fable.calibration import calibrate

        result = calibrate(args.task, args.model, args.validation, args.limit)
        print(json.dumps({"temperature": result["temperature"]}))
    elif args.command == "track-report":
        import mlflow

        from fable.tracking import log_report

        saved = json.loads((args.model / "training_report.json").read_text(encoding="utf-8"))
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        with mlflow.start_run() as run:
            mlflow.log_param("record_origin", "imported_training_report")
            log_report(args.model, saved)
            print(run.info.run_id)
    elif args.command == "rank":
        from fable.ranking import evaluate_ranking

        rank_result = evaluate_ranking(args.model, args.data, args.embedding_model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rank_result, indent=2), encoding="utf-8")
    elif args.command == "evaluate-annotations":
        from fable.pipeline_metrics import aggregate

        print(json.dumps(aggregate(args.data), indent=2))
    elif args.command == "compare-weights":
        from fable.weighting import compare_weights

        print(json.dumps(compare_weights(args.data), indent=2))
    elif args.command == "prepare-fever":
        from fable.fever import prepare_fever

        print(json.dumps(prepare_fever(args.claims, args.wiki, args.output)))
    elif args.command == "prepare-climate":
        from fable.climate import prepare_climate

        prepare_climate(args.data, args.revision)
    elif args.command == "demo":
        from fable import Document, Fable
        from fable.generation import extractive, groq_answer

        request = json.loads(args.input.read_text(encoding="utf-8"))
        docs = [Document.model_validate(d) for d in request["documents"]]
        from fable.settings import ScoringConfig

        scoring = ScoringConfig.from_file(args.scoring) if args.scoring else None
        evidence_report = Fable.from_pretrained(
            args.model, relevance_path=args.relevance, config=scoring
        ).evaluate(request["question"], docs)
        print(evidence_report.model_dump_json(indent=2))
        print(
            groq_answer(request["question"], evidence_report, docs)
            if args.groq
            else extractive(evidence_report, docs)
        )


if __name__ == "__main__":
    main()
