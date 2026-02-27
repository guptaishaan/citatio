"""PMC Benchmark Dataset Builder + Evaluator for the ASES pipeline."""


def __getattr__(name):
    if name in (
        "ParsedArticle",
        "AnnotatedSentence",
        "CitedReference",
    ):
        from .pmc_parser import ParsedArticle, AnnotatedSentence, CitedReference

        return {"ParsedArticle": ParsedArticle, "AnnotatedSentence": AnnotatedSentence, "CitedReference": CitedReference}[name]
    if name == "PMCFetcher":
        from .pmc_fetcher import PMCFetcher

        return PMCFetcher
    if name == "DatasetBuilder":
        from .build_dataset import DatasetBuilder

        return DatasetBuilder
    if name == "BenchmarkEvaluator":
        from .evaluate import BenchmarkEvaluator

        return BenchmarkEvaluator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ParsedArticle",
    "AnnotatedSentence",
    "CitedReference",
    "PMCFetcher",
    "DatasetBuilder",
    "BenchmarkEvaluator",
]
