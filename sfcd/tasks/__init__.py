"""Task types. `get_task(name)` returns one; each builds its contexts and train/val/test splits and scores
answers. The paper uses knowledge, arbitrary_labels and math_methods (math_methods builds on method_math)."""
from sfcd.tasks.arbitrary_labels import ArbitraryLabelTask
from sfcd.tasks.base import Context, Example, Task
from sfcd.tasks.knowledge import KnowledgeTask
from sfcd.tasks.math_methods import MathMethodsTask
from sfcd.tasks.method_math import MethodMathTask

_REGISTRY = {
    "arbitrary_labels": ArbitraryLabelTask,
    "knowledge": KnowledgeTask,
    "method_math": MethodMathTask,
    "math_methods": MathMethodsTask,
}


def get_task(name: str) -> Task:
    if name not in _REGISTRY:
        raise KeyError(f"unknown task {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


__all__ = ["Context", "Example", "Task", "get_task"]
