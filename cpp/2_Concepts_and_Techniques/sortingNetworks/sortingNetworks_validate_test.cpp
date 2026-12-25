// Host-only regression test. Build with:
// c++ -std=c++17 sortingNetworks_validate.cpp sortingNetworks_validate_test.cpp -o validate
#include <stdio.h>

#include "sortingNetworks_common.h"

int main()
{
    // Both batches have repeated keys. The sample uses global input indices as values.
    uint input[]      = {2, 1, 2, 1, 1, 2, 1, 2};
    uint sorted[]     = {1, 1, 2, 2, 1, 1, 2, 2};
    uint valid[]      = {3, 1, 2, 0, 4, 6, 5, 7};
    uint duplicate[]  = {3, 3, 2, 0, 4, 6, 5, 7};
    uint crossBatch[] = {4, 1, 2, 0, 3, 6, 5, 7};
    uint wrongKey[]   = {2, 1, 3, 0, 4, 6, 5, 7};

    if (!validateSortedKeys(sorted, input, 2, 4, 3, 1))
        return 1;

    int failures = 0;
    failures += !validateValues(sorted, valid, input, 2, 4);
    failures += validateValues(sorted, duplicate, input, 2, 4);
    failures += validateValues(sorted, crossBatch, input, 2, 4);
    failures += validateValues(sorted, wrongKey, input, 2, 4);
    if (failures)
        fprintf(stderr, "%d unexpected validation results\n", failures);
    return failures;
}
