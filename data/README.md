---
license: cc-by-4.0
language: [en]
pretty_name: Mock MRO unscheduled component removals
task_categories: [tabular-classification]
tags: [aviation, predictive-maintenance, synthetic, imbalanced]
size_categories: [100K<n<1M]
configs:
  - config_name: snapshots
    default: true
    data_files: snapshots.parquet
  - config_name: removals
    data_files: removals.parquet
  - config_name: aircraft
    data_files: aircraft.parquet
---

# Mock MRO unscheduled component removals

**Fully simulated.** No real aircraft, operator, vendor or reliability data is included, and no rate was fitted to a real fleet. Use it to test methods, not to draw conclusions about real components.

120 aircraft, two years (2024 to 2025), 14 monitored positions per aircraft, eight component types.

| Config | Rows | One row is |
| --- | --- | --- |
| `snapshots` | 573,497 | One installed component, every 10 flight cycles (FC) |
| `removals` | 4,140 | One removal, scheduled or unscheduled |
| `aircraft` | 120 | One aircraft |

## How it was simulated

1. **Fleet:** 120 aircraft, 4 types, 3 climate regions, 14 monitored positions each.
2. **Component life:** drawn from a Weibull distribution that depends on component type, vendor, climate and number of earlier repairs.
3. **Degradation:** a hidden wear variable starts about 130 FC before failure. It shifts the sensors and makes fault messages more frequent. By assumption, 12% of failures give no warning. Some units degrade, then recover after on-wing work. The wear variable is not included in the data.
4. **Removal and repair:** the component is removed, given a shop finding and replaced. A repaired unit can return on another aircraft.
5. **Snapshots and label:** one row per installed component every 10 FC, labelled from the removal dates.
6. **Data errors:** added on purpose, listed below.

## Main columns of `snapshots`

| Column | Meaning |
| --- | --- |
| `label` | 1 if an unscheduled removal follows within 30 FC (2.1% of labelled rows). Empty when the window runs past the end of the data: drop these rows, do not treat them as 0 |
| `aircraft_id`, `component_sn`, `install_id`, `position` | Identifiers. A serial number can move between aircraft; `install_id` is one stay on one aircraft |
| `aircraft_fc` | Aircraft cycles since the data starts |
| `cycles_since_install`, `cycles_since_new`, `hours_since_install` | Usage |
| `vibration_ips`, `temperature` + `temperature_unit`, `pressure_psi`, `current_a` | Sensor averages. Empty when not fitted or not received |
| `fault_count`, `fault_code`, `fault_severity`, `pilot_report_count` | Events in the 10 FC before the snapshot |
| `prior_unscheduled_removals`, `last_shop_finding`, `cycles_since_onwing_work` | Maintenance history |

## Deliberate data problems

Random sensor dropouts (3% of values), whole-aircraft outages, `-999` codes, spikes (4 to 12 times), Fahrenheit readings on six aircraft, inconsistent vendor names, 0.1% duplicate rows, and a vendor that first appears in July 2025.

## Avoid leakage

Split by time **and** `aircraft_id` **and** `component_sn`, and leave a 30 FC gap at each time boundary. `removals` holds future information: join only rows dated before the snapshot.
