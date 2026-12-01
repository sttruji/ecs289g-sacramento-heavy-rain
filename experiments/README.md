# Attribution results

Share of the improved random forest's forecast skill lost when each input group is shuffled or removed (train + val winters, 1973–2018; 90% confidence intervals in brackets). A negative value means the model does better without the group.

| Input group | Inputs | Skill lost when shuffled (90% CI) | Skill lost when removed (90% CI) |
|---|---|---|---|
| Wind | 10 | 39% (20 to 58) | 25% (10 to 39) |
| Pressure | 8 | 20% (6 to 33) | 16% (4 to 28) |
| Moisture (dew point, moisture flow) | 6 | 7% (0 to 13) | 6% (1 to 11) |
| Temperature | 4 | 1% (−2 to 3) | 0% (−3 to 4) |
| Rain | 4 | −3% (−6 to 0) | −6% (−9 to −2) |
| San Francisco (KSFO) | 16 | 45% (24 to 65) | 28% (15 to 40) |
| Sacramento (KSAC) | 16 | 26% (10 to 42) | 4% (−8 to 15) |
| Evening, 6 pm–midnight | 12 | 71% (42 to 98) | 41% (25 to 57) |
| Daily averages | 20 | 8% (−2 to 17) | 2% (−6 to 11) |

## Conclusion

- **Wind and pressure carry most of the skill.** Rain and temperature add none.
- **San Francisco matters more than Sacramento.** Storms reach the coast first.
- **Evening (last 6 h) inputs beat whole-day averages.**
- **Warning pattern learned:** pressure falls and San Francisco wind turns south-easterly the evening before heavy rain.
