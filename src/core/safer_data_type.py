from abc import abstractmethod, ABC
from typing import Self
from types import MethodType

class SaferDataType(ABC):
    """
        Used to define types that should behave effectively as immutable by default with the option 
        for behaviors reserved for mutable data structures 
        
        Though Python does not allow true total immutability, this ABC mimics
        the behavior on the most common usage paths. This is important for managing
        what should exist in memory, as well as make circular references hard(er) to
        accidentally create. Minimizing circular references makes refcount behaviors more 
        predictable, and thus __del__ more reliable to catch mistakes.
    """

    """
        Dunder forbidden to prevent naive setting of attributes on instances of this type.
    """
    def __setattr__(self, name, value) -> None: raise Exception("dunder-forbidden") # TODO make a more precise exception type and message

    """
        Dunder forbidden to prevent naive deletion of attributes on instances of this type.
    """
    def __delattr__(self, name) -> None: raise Exception("dunder-forbidden") # TODO make a more precise exception type and message

    """
        Naive deleting does not guarantee that the RTE will fully delete the memory 
        immediately, so to get liveliness guarantees, manually reset the mutable data
        for all cases when __del__ is/would be called. This combined with ensuring that
        all reads are copies and not references minimizes circular references, which
        can delay when this dunder is called when the instance becomes unreachable.
    """
    def __del__(self) -> None: self.reset() 

    """
        Automatically only returns deepcopy from any nested mutables that aren't a bounded method,
        and does so without relying on copy.deepcopy. Let it throw if the given mutable having deepcopy()
        called on does not have the method. This dunder is called on every attribute reference, which
        includes methods, dunders, and even circular references, for example, even the act of referencing 
        SaferDataType.__getattribute__ itself.

        Standard value types and instance methods will be returned as normal. Everything else 
        will be called with deepcopy().
    """
    _VALID_IMMUTABLE_TYPES = set([int, float, str, bool, tuple])
    def __getattribute__(self, name): 
        val = object.__getattribute__(self, name)

        not_a_valid_immutable = type(val) not in SaferDataType._VALID_IMMUTABLE_TYPES
        not_an_instance_method = type(val) is not MethodType

        if not_a_valid_immutable and not_an_instance_method: 
            try: return object.__getattribute__(val, "deepcopy")(self=val)
            except Exception as e: raise AttributeError("failed-to-deepcopy", e)
        else:
            return val 

    """ 
        Forbidding these dunders in favor of a handrolled copy method avoids having to deal with things such as memoization quirks within 
        copy tools callers like the copy package. Rather than constantly  Avoiding the copy module and its expecations avoids needing to keep 
        track of their APIs and their side effect behaviors. For example, copy.deepcopy  allows supplying a memoization object, which is bad
        for structures that hold sensitive information and don't want that information to live in memory for longer than needs to be.
    """
    def __copy__(self) -> None: raise Exception("dunder-forbidden") # TODO make a more precise exception type and message
    def __deepcopy__(self) -> None: raise Exception("dunder-forbidden") # TODO make a more precise exception type and message

    @abstractmethod
    def deepcopy(self, **kwargs) -> Self: raise Exception("need-method-overwrite")

    """
        For zeroing out all present data to their base values.
    """
    @abstractmethod
    def reset(self, **kwargs) -> None: raise Exception("need-method-overwrite")
