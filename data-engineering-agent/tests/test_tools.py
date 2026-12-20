from tools.data_quality_tools import (
    inspect_schema,
    check_missing_values,
    check_duplicates,
    profile_dataset
)

print("\n--- SCHEMA ---")
print(inspect_schema.invoke({}))

print("\n--- MISSING VALUES ---")
print(check_missing_values.invoke({}))

print("\n--- DUPLICATES ---")
print(check_duplicates.invoke({}))

print("\n--- DATASET PROFILE ---")
print(profile_dataset.invoke({}))