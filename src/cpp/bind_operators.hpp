#pragma once

#include "bind_common.hpp"
#include "operators.hpp"

// All array views are borrowed from an immutable descriptor tuple held for
// the duration of one call. Only user-supplied functions reacquire the GIL.
template <class T> Action<T> parse_action(nb::handle desc, idx_t n);
