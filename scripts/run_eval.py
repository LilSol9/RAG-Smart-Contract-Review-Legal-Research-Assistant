"""
Run RAGAS evaluation from the command line.

Usage:
    python scripts/run_eval.py --test-set builtin --metrics faithfulness,answer_relevance
    python scripts/run_eval.py --sample-limit 50 --output results.json
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def main():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument("--test-set", default="builtin", help="Test set ID or 'builtin'")
    parser.add_argument("--metrics", default="faithfulness,answer_relevance,context_precision",
                        help="Comma-separated metric names")
    parser.add_argument("--sample-limit", type=int, default=20, help="Max samples")
    parser.add_argument("--output", help="Output JSON file path")
    args = parser.parse_args()

    from src.services.evaluator import RAGASEvaluator

    metrics_list = [m.strip() for m in args.metrics.split(",")]

    evaluator = RAGASEvaluator()

    run_id = f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

    logger.info("Starting evaluation: run_id=%s, metrics=%s, sample_limit=%d",
                run_id, metrics_list, args.sample_limit)

    report = await evaluator.run_evaluation(
        run_id=run_id,
        test_set_id=args.test_set if args.test_set != "builtin" else None,
        metrics=metrics_list,
        sample_limit=args.sample_limit,
    )

    # Print results
    print("\n" + "=" * 50)
    print(f"Evaluation Report: {run_id}")
    print(f"Samples: {report.sample_count}")
    print("-" * 50)
    for m in report.metrics:
        print(f"  {m.metric:25s} : {m.score:.4f}  ({m.description})")
    print("=" * 50)

    # Save to file
    if args.output:
        output_data = {
            "run_id": run_id,
            "sample_count": report.sample_count,
            "metrics": [
                {"metric": m.metric, "score": m.score, "description": m.description}
                for m in report.metrics
            ],
            "timestamp": datetime.utcnow().isoformat(),
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    asyncio.run(main())
