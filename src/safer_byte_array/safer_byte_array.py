import ctypes, sys
from typing import Self

from src.safer_data_type.safer_data_type import SaferDataType

class SaferByteArray(SaferDataType):
    __slots__ = ("_ba")
    
    _ba: bytearray 

    def __init__(self, num_of_bytes: int): object.__setattr__(self, "_ba", bytearray(num_of_bytes))

    def __buffer__(self, flags) -> memoryview: return memoryview(object.__getattribute__(self, "_ba"))

    def __release_buffer__(self, view: memoryview): view.release()

    def deepcopy(self, **kwargs) -> Self:
        constructor = type(self)    

        """
            1. Get the underlying byte array looking to be copied, and make a new Self instance. Then,
            get the reference to the byte array created within it on construction.
        """
        ba = object.__getattribute__(self, "_ba")

        deepcopy = constructor(num_of_bytes=len(ba))
        deepcopy_ba = object.__getattribute__(deepcopy, "_ba")

        """
            2. Get the number of full words supported by the system that are present in the given byte_array, 
            the remainder bytes whos sum can fit in a single word, and the C type to cast the byte array pointers to 
            in order to ensure pointer arithmetic is consistent.
        """
        type_to_cast_to: type[ctypes.c_uint16] | type[ctypes.c_uint32] | type[ctypes.c_uint64]
        word_size_in_bytes: int

        if sys.maxsize == 0xFFFFFFFFFFFFFFFF:   
            type_to_cast_to = ctypes.c_uint64
            word_size_in_bytes = 8
        elif sys.maxsize == 0xFFFFFFFF:         
            type_to_cast_to = ctypes.c_uint32
            word_size_in_bytes = 4
        elif sys.maxsize == 0xFFFF:             
            type_to_cast_to = ctypes.c_uint16
            word_size_in_bytes = 2
        else:                                   
            raise Exception("ctype-cast-failed") # TODO replace with a more precise exception

        remainder_num_of_bytes: int = len(ba) % word_size_in_bytes
        num_of_filled_words: int = len(ba) // word_size_in_bytes
        num_of_words: int = num_of_filled_words + 1 if remainder_num_of_bytes > 0 else num_of_filled_words

        ptr_byte_array = ctypes.cast(
            (ctypes.c_char * len(ba)).from_buffer(ba),
            ctypes.POINTER(type_to_cast_to)
        )
        ptr_deepcopy_byte_array = ctypes.cast(
            (ctypes.c_char * len(deepcopy_ba)).from_buffer(deepcopy_ba),
            ctypes.POINTER(type_to_cast_to)
        )

        """
            3. Set each word within the deepcopy byte array to 0, and then do a bitwise-OR matching the system word size. 
        """
        for i in range(num_of_words): ptr_deepcopy_byte_array[i] = ptr_deepcopy_byte_array[i] | ptr_byte_array[i]

        return deepcopy

    def reset(self, **kwargs):
        ba: bytearray = object.__getattribute__(self, "_ba")
        ctypes.memset((ctypes.c_char * len(ba)).from_buffer(ba), 0, len(ba))

