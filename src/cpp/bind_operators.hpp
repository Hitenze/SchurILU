#pragma once

#include "bind_common.hpp"
#include "operators.hpp"

template <class T> Action<T> parse_action(nb::handle desc, idx_t n, Executor exec = {});
