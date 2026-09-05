import sys
from typing import Self, Any

import numpy as np

from src.core.safer_data_type import SaferDataType
from src.core.safer_byte_array import SaferByteArray

class uint32_t(SaferDataType):
    __slots__ = (
        "_safer_byte_array",
        "check_for_cast_truncation",
        "check_for_arithmetic_out_of_bounds",
        "buffer_protocol_enabled",
        "castable_to_vanilla_enabled"
        )
    
    _safer_byte_array: SaferByteArray # not safe for direct ref, needs object.__getattribute__

    check_for_cast_truncation: bool # check whether casting an integer (vanilla or hardened) will force truncation.
    check_for_arithmetic_out_of_bounds: bool # check whether an operation could result in an integer overflow or underflow.
    buffer_protocol_enabled: bool 
    castable_to_vanilla_enabled: bool

    NUM_OF_BYTES = 4 # safe for direct ref since its a vanilla value type
    NP_DATA_TYPE = np.uint32 # not safe for direct ref, needs object.__getattribute__

    def __init__(
        self,
        val: int | None = None,

        check_for_cast_truncation: bool = True,
        check_for_arithmetic_out_of_bounds: bool = True,
        buffer_protocol_enabled: bool = False,
        castable_to_vanilla_enabled: bool = False
        ): 
        self.check_for_cast_truncation = check_for_cast_truncation
        self.check_for_arithmetic_out_of_bounds = check_for_arithmetic_out_of_bounds
        self.buffer_protocol_enabled = buffer_protocol_enabled
        self.castable_to_vanilla_enabled = castable_to_vanilla_enabled

        hardened_byte_array = SaferByteArray(num_of_bytes=self.NUM_OF_BYTES)
        object.__setattr__(self, "_safer_byte_array", hardened_byte_array)

        # TODO implement convertion of an arbitrary val to bytearray representation of the given fixed integer width.
        if val:
            if check_for_cast_truncation:
                pass
            else:
                pass

    def __buffer__(self, flags: int) -> memoryview: return memoryview(object.__getattribute__(self, "_safer_byte_array"))

    def __release_buffer__(self, view: memoryview) -> None: view.release()

    def __add__(self, other: Self) -> Self:
        NP_DATA_TYPE = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check

        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

        # correctness check
        if self.check_for_arithmetic_out_of_bounds or other.check_for_arithmetic_out_of_bounds:
            diff_instance = SaferByteArray(num_of_bytes=self.NUM_OF_BYTES)
            diff_np = np.frombuffer(object.__getattribute__(diff_instance, "_safer_byte_array"), dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

            np.subtract(np.iinfo(NP_DATA_TYPE).max, other_np, out=diff_np)
            
            # should return a numpy array with length=1 containing a boolean
            if np.greater(base_np, diff_np)[0]: raise Exception("integer-overflow") # TODO replace with more precise exception

        new_instance = type(self)() # constructor compatible with the Self type
        new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

        # misc operations assuming already correct up to this point
        if self.check_for_arithmetic_out_of_bounds or other.check_for_arithmetic_out_of_bounds: 
            object.__setattr__(new_instance, "check_for_arithmetic_out_of_bounds", True) # at least one of the arguments checks for overflow, so ensure the produced instance does as well.

        new_np = np.frombuffer(new_ba, dtype=NP_DATA_TYPE)

        np.add(base_np, other_np, out=new_np)

        return new_instance

    def __sub__(self, other: Self) -> Self:
        NP_DATA_TYPE = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check

        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

        if (self.check_for_arithmetic_out_of_bounds or other.check_for_arithmetic_out_of_bounds) and np.less(base_np, other_np)[0]: raise Exception("integer-underflow") # TODO replace with more precise exception

        new_instance = type(self)() # constructor compatible with the Self type
        new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

        if self.check_for_arithmetic_out_of_bounds or other.check_for_arithmetic_out_of_bounds: object.__setattr__(new_instance, "check_for_arithmetic_out_of_bounds", True) # at least one of the arguments checks for overflow, so ensure the produced instance does as well.

        new_np = np.frombuffer(new_ba, dtype=NP_DATA_TYPE)

        np.subtract(base_np, other_np, out=new_np)

        return new_instance

    def __mul__(self, other: Self) -> Self:
        NP_DATA_TYPE = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

        constructor = type(self)

        # multiply by 0 on either side should return the already zeroed new instance directly
        if np.equal(base_np, 0)[0] or np.equal(other_np, 0)[0]: 
            new_instance = constructor() # constructor compatible with the Self type
            new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

            return new_instance

        if self.check_for_arithmetic_out_of_bounds or other.check_for_arithmetic_out_of_bounds:
            max_safe_term_instance = SaferByteArray(num_of_bytes=self.NUM_OF_BYTES)
            max_safe_term_np = np.frombuffer(object.__getattribute__(max_safe_term_instance, "_safer_byte_array"), dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

            # separate out the comparison to minimize multiple hits to the ALU given arbitrary word sizes.
            larger_of_two: int = 0 if np.greater(base_np, other_np) else 1 

            # Can assume that 0 and 1 will fit all word sizes for systems since you can't go lower than 1 bit.
            larger_of_two_np = base_np if larger_of_two == 0 else other_np
            smaller_of_two_np = base_np if larger_of_two != 0 else other_np

            np.floor_divide(np.iinfo(NP_DATA_TYPE).max, larger_of_two_np, out=max_safe_term_np)

            # should return a numpy array with length=1 containing a boolean
            if np.greater(smaller_of_two_np, max_safe_term_np)[0]: raise Exception("integer-overflow") # TODO replace with more precise exception

        new_instance = constructor() # constructor compatible with the Self type
        new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

        new_np = np.frombuffer(new_ba, dtype=NP_DATA_TYPE)

        np.multiply(base_np, other_np, out=new_np)

        return new_instance

    def __floordiv__(self, other: Self) -> Self:
        NP_DATA_TYPE = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check

        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

        # Dividing any numerator by 0 should always throw 
        if np.equal(other_np, 0)[0]: raise Exception("divide-by-zero") # TODO replace with better exception

        constructor = type(self)

        # Dividing 0 by any denominator, or a denominator larger than a numerator, should return the already zeroed 
        # new instance directly since it is floor division on a non-float.
        if np.equal(base_np, 0)[0] or np.greater(other_np, base_np): 
            new_instance = constructor() # constructor compatible with the Self type
            new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

            return new_instance
    
        new_instance = constructor() # constructor compatible with the Self type
        new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

        new_np = np.frombuffer(new_ba, dtype=NP_DATA_TYPE)

        np.floor_divide(base_np, other_np, out=new_np)

        return new_instance

    def __truediv__(self, other: Self) -> Self: raise Exception("dunder-forbidden") # TODO replace with more precise exception

    def __mod__(self, other: Self) -> Self:
        NP_DATA_TYPE = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check

        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=NP_DATA_TYPE) # should return a length=1 numpy arr with the value in it

        # Modulo of 0 should always throw 
        if np.equal(other_np, 0)[0]: raise Exception("modulo-by-zero")

        constructor = type(self)

        # Modulo on 0, should return an already zeroed new instance.
        if np.equal(base_np, 0)[0]: return constructor() 

        # Modulo on a value smaller than the applied modulo should return a copy of the base value, since that matches the applied modulo.
        if np.greater(other_np, base_np): return self.deepcopy()

        new_instance = constructor() 
        new_ba: bytearray = object.__getattribute__(new_instance, "_safer_byte_array")

        new_np = np.frombuffer(new_ba, dtype=NP_DATA_TYPE)

        np.mod(base_np, other_np, out=new_np)

        return new_instance

    def __divmod__(self, other: Self) -> tuple[Self, Self]:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check

        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it

        # Division/Modulo of 0 should always throw 
        if np.equal(other_np, 0)[0]: raise Exception("modulo-by-zero") # TODO replace with more precise exception

        constructor = type(self)

        # Division/Modulo on 0, should return an already zeroed new instance.
        if np.equal(base_np, 0)[0]: 
            division_outcome_instance = constructor()
            modulo_outcome_instance = constructor()

            return (division_outcome_instance, modulo_outcome_instance)

        # Division or Modulo on a value smaller than the applied modulo should return a copy of the base value, since that matches the applied modulo.
        if np.greater(other_np, base_np): 
            division_outcome_instance = constructor()
            modulo_outcome_instance = self.deepcopy()

            return (division_outcome_instance, modulo_outcome_instance)

        division_outcome_instance = constructor() 
        division_outcome_ba: bytearray = object.__getattribute__(division_outcome_instance, "_safer_byte_array")
        division_outcome_np = np.frombuffer(division_outcome_ba, dtype=np_data_type)

        modulo_outcome_instance = constructor()
        modulo_outcome_ba: bytearray = object.__getattribute__(modulo_outcome_instance, "_safer_byte_array")
        modulo_outcome_np = np.frombuffer(modulo_outcome_ba, dtype=np_data_type)

        outcome_tuple = (division_outcome_np, modulo_outcome_np)

        np.divmod(base_np, other_np, out=outcome_tuple)

        return (division_outcome_instance, modulo_outcome_instance)

    def __pow__(self, exponent: Self, modulo: Self | None = None) -> Self:         
        constructor = type(self)
        safe_0: Self = constructor(val=0)

        # handle low hanging fruit for single bit scenarios separately to simplify the rest of the implementation.
        if modulo == safe_0: raise Exception ("modulo-by-zero") # TODO change to more precise exception

        safe_1: Self = constructor(val=1)

        if exponent == safe_0: return safe_1.deepcopy()
        if exponent == safe_1 or self == safe_1 or self == safe_0: return self.deepcopy()

        safe_2: Self = constructor(val=2)

        if modulo is None:
            safe_total_exponentiation_exponent: Self = safe_1
            safe_total_product: Self = self

            try:
                while safe_total_exponentiation_exponent < exponent:
                    safe_local_exponentiation_exponent: Self = safe_1
                    safe_local_product: Self = self

                    while safe_local_exponentiation_exponent + safe_total_exponentiation_exponent < exponent:
                        try:
                            # just do the math directly, since the __mul__ implementation already checks and throws if the operation with given operands would result in an overflow.
                            safe_new_exponentiation_exponent = safe_local_exponentiation_exponent * safe_2

                            if safe_new_exponentiation_exponent + safe_total_exponentiation_exponent > exponent: break

                            safe_local_exponentiation_exponent = safe_new_exponentiation_exponent
                            safe_local_product = safe_local_product * safe_local_product
                        except Exception as e: raise Exception("inner-pow-overflow") from e # TODO replace with better exception

                    # when this point is reached, try to merge what was computed in the inner loop to the global communatively.
                    safe_total_product = safe_total_product * safe_local_product
                    safe_total_exponentiation_exponent = safe_total_exponentiation_exponent + safe_local_exponentiation_exponent
            except Exception as e: raise Exception("pow-overflow") from e # TODO replace with better exception

            return safe_total_product.deepcopy()
        else:
            try:
                safe_result = safe_1
                safe_base = self % modulo
                safe_exponent = exponent

                while safe_exponent > safe_0:
                    if safe_exponent % safe_2 != safe_0: safe_result = (safe_result * safe_base) % modulo

                    safe_base = (safe_base * safe_base) % modulo
                    safe_exponent = safe_exponent // safe_2

                return safe_result.deepcopy()
            except Exception as e: raise Exception("powmod-overflow") from e # TODO replace with better exception

    def __radd__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rsub__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rmul__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rfloordiv__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rtruediv__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rmod__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rdivmod__(self, other: Self) -> None: raise Exception("dunder-forbidden")

    def __rpow__(self, x: Self, mod: Self | None = None) -> None: raise Exception("dunder-forbidden")
    
    def __and__(self, other: Self) -> Self:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        and_outcome_instance = type(self)() 
        and_outcome_ba: bytearray = object.__getattribute__(and_outcome_instance, "_safer_byte_array")
        and_outcome_np = np.frombuffer(and_outcome_ba, dtype=np_data_type)

        np.bitwise_and(base_np, other_np, out=and_outcome_np)

        return and_outcome_instance

    def __or__(self, other: Self) -> Self:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        or_outcome_instance = type(self)() 
        or_outcome_ba: bytearray = object.__getattribute__(or_outcome_instance, "_safer_byte_array")
        or_outcome_np = np.frombuffer(or_outcome_ba, dtype=np_data_type)

        np.bitwise_or(base_np, other_np, out=or_outcome_np)

        return or_outcome_instance

    def __xor__(self, other: Self) -> Self:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        xor_outcome_instance = type(self)() 
        xor_outcome_ba: bytearray = object.__getattribute__(xor_outcome_instance, "_safer_byte_array")
        xor_outcome_np = np.frombuffer(xor_outcome_ba, dtype=np_data_type)

        np.bitwise_xor(base_np, other_np, out=xor_outcome_np)

        return xor_outcome_instance

    def __lshift__(self, other: Self) -> Self:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        lshift_outcome_instance = type(self)() 
        lshift_outcome_ba: bytearray = object.__getattribute__(lshift_outcome_instance, "_safer_byte_array")
        lshift_outcome_np = np.frombuffer(lshift_outcome_ba, dtype=np_data_type)

        np.bitwise_left_shift(base_np, other_np, out=lshift_outcome_np)

        return lshift_outcome_instance

    def __rshift__(self, other: Self) -> Self:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        rshift_outcome_instance = type(self)() 
        rshift_outcome_ba: bytearray = object.__getattribute__(rshift_outcome_instance, "_safer_byte_array")
        rshift_outcome_np = np.frombuffer(rshift_outcome_ba, dtype=np_data_type)

        np.bitwise_right_shift(base_np, other_np, out=rshift_outcome_np)

        return rshift_outcome_instance

    def __rand__(self, other: Self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __ror__(self, other: Self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __rxor__(self, other: Self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __rlshift__(self, other: Self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __rrshift__(self, other: Self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __neg__(self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __pos__(self) -> Self: return self

    def __invert__(self) -> Self:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it

        not_outcome_instance = type(self)() 
        not_outcome_ba: bytearray = object.__getattribute__(not_outcome_instance, "_safer_byte_array")
        not_outcome_np = np.frombuffer(not_outcome_ba, dtype=np_data_type)

        np.bitwise_not(base_np, out=not_outcome_np)

        return not_outcome_instance

    def __trunc__(self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __ceil__(self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __floor__(self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __round__(self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __getnewargs__(self) -> None: raise Exception("dunder-forbidden") # TODO replace with better exception

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Self): raise Exception("incompatible-types-compared") # TODO replace with more precise exception

        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        eq_outcome_instance = type(self)() 
        eq_outcome_ba: bytearray = object.__getattribute__(eq_outcome_instance, "_safer_byte_array")
        eq_outcome_np = np.frombuffer(eq_outcome_ba, dtype=np_data_type)

        np.equal(base_np, other_np, out=eq_outcome_np)

        return bool(eq_outcome_instance)

    def __ne__(self, other: object) -> bool: 
        if not isinstance(other, Self): raise Exception("incompatible-types-compared") # TODO replace with more precise exception

        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        ne_outcome_instance = type(self)() 
        ne_outcome_ba: bytearray = object.__getattribute__(ne_outcome_instance, "_safer_byte_array")
        ne_outcome_np = np.frombuffer(ne_outcome_ba, dtype=np_data_type)

        np.equal(base_np, other_np, out=ne_outcome_np)

        return not bool(ne_outcome_instance)

    def __lt__(self, other: Self) -> bool:
        if not isinstance(other, Self): raise Exception("incompatible-types-compared") # TODO replace with more precise exception

        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        eq_outcome_instance = type(self)() 
        eq_outcome_ba: bytearray = object.__getattribute__(eq_outcome_instance, "_safer_byte_array")
        eq_outcome_np = np.frombuffer(eq_outcome_ba, dtype=np_data_type)

        np.less(base_np, other_np, out=eq_outcome_np)

        return bool(eq_outcome_instance)

    def __le__(self, other: Self) -> bool:
        if not isinstance(other, Self): raise Exception("incompatible-types-compared") # TODO replace with more precise exception

        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        eq_outcome_instance = type(self)() 
        eq_outcome_ba: bytearray = object.__getattribute__(eq_outcome_instance, "_safer_byte_array")
        eq_outcome_np = np.frombuffer(eq_outcome_ba, dtype=np_data_type)

        np.less_equal(base_np, other_np, out=eq_outcome_np)

        return bool(eq_outcome_instance)

    def __gt__(self, other: Self) -> bool:
        if not isinstance(other, Self): raise Exception("incompatible-types-compared") # TODO replace with more precise exception

        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        eq_outcome_instance = type(self)() 
        eq_outcome_ba: bytearray = object.__getattribute__(eq_outcome_instance, "_safer_byte_array")
        eq_outcome_np = np.frombuffer(eq_outcome_ba, dtype=np_data_type)

        np.greater(base_np, other_np, out=eq_outcome_np)

        return bool(eq_outcome_instance)

    def __ge__(self, other: Self) -> bool:
        if not isinstance(other, Self): raise Exception("incompatible-types-compared") # TODO replace with more precise exception

        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")
        other_ba: bytearray = object.__getattribute__(other, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it
        other_np = np.frombuffer(other_ba, dtype=np_data_type)

        eq_outcome_instance = type(self)() 
        eq_outcome_ba: bytearray = object.__getattribute__(eq_outcome_instance, "_safer_byte_array")
        eq_outcome_np = np.frombuffer(eq_outcome_ba, dtype=np_data_type)

        np.greater_equal(base_np, other_np, out=eq_outcome_np)

        return bool(eq_outcome_instance)

    def __str__(self) -> str: raise Exception("dunder-forbidden")

    def __float__(self) -> float:
        castable_to_vanilla_enabled = object.__getattribute__(self, "castable_to_vanilla_enabled")

        if not castable_to_vanilla_enabled: raise Exception("dunder-forbidden") # TODO replace with more precise exception

        base_ba = object.__getattribute__(self, "_safer_byte_array")

        int_form = int.from_bytes(base_ba, byteorder=sys.byteorder, signed=False)

        return float(int_form)

    def __int__(self) -> int:
        castable_to_vanilla_enabled = object.__getattribute__(self, "castable_to_vanilla_enabled")

        if not castable_to_vanilla_enabled: raise Exception("dunder-forbidden") # TODO replace with more precise exception

        base_ba = object.__getattribute__(self, "_safer_byte_array")

        int_form = int.from_bytes(base_ba, byteorder=sys.byteorder, signed=False)

        return int_form

    def __index__(self, n: Self) -> Self: return self.deepcopy()

    def __abs__(self) -> Self:  return self.deepcopy()

    def __hash__(self) -> int: raise Exception("dunder-forbidden") # TODO replace with more precise exception

    def __bool__(self) -> bool:
        np_data_type = object.__getattribute__(self, "NP_DATA_TYPE") # since these types aren't a valid type for the ABC __getattribute__ check
    
        base_ba: bytearray = object.__getattribute__(self, "_safer_byte_array")

        base_np = np.frombuffer(base_ba, dtype=np_data_type) # should return a length=1 numpy arr with the value in it

        return np.greater(base_np, 0)[0]

    def __getitem__(self, position: Self) -> Self:
        """
            Return the value of the given bit retaining positional semantics
        """
        if not isinstance(position, Self): raise Exception("invalid-index") # TODO replace with better exception

        constructor = type(self)

        if position > constructor(val=31): raise Exception("index-too-large") # TODO replace with better exception

        safe_1 = constructor(val=1)

        applied_mask = (self & (safe_1 << position)) 

        return safe_1.deepcopy() if applied_mask > safe_1 else constructor(val=0)

    # to prevent things like pickling
    def __reduce__(self) -> str | tuple[Any, ...]: raise Exception("dunder-forbidden") # TODO replace with better exception

    def deepcopy(self, **kwargs) -> Self:
        # still need to implement
        pass

    def reset(self, **kwargs) -> None:
        # still need to implement
        pass
