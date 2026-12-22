# Water Stress Map for Rice Farms

**This project makes a map showing which rice farms may be running short of water, which have enough,
and which have too much. A new map can be made every 14 days.**

This page is for farmers, local communities and local government units (LGUs). You do not need a
technical background to read it.

*For developers: setup, settings and formulas are in the [technical guide](docs/TECHNICAL.md).*

## What is water stress?

A crop drinks water from the soil through its roots. **Water stress happens when the soil no longer
holds enough water for what the crop needs.** The plant is thirsty, so it grows more slowly, and the
harvest can be smaller.

Think of the soil as a water tank under your field:

- **Rain and irrigation** fill the tank.
- **The crop, the sun and the wind** draw water out of it.
- **Extra water** runs off the field or drains deep into the ground.

When more water goes out than comes in, the level drops. Rice is a thirsty crop: it can start to feel
stress when only about one-fifth of the tank has been used, even if the soil does not look very dry.

## What do the colors on the map mean?

**Where rice is growing:**

| Color | Status | What it means | What to do |
|---|---|---|---|
| 🔴 Red | **Severe shortage** | The tank is less than one-quarter full. The crop is very thirsty. | Check the field right away. Water it first if you can. |
| 🟠 Orange | **Moderate shortage** | The level is below what rice needs. | Check the field soon and plan irrigation. |
| 🟢 Green | **Enough water** | The soil has the water the crop needs. | Continue your usual care and keep watching the field. |
| 🔵 Blue | **Too much water** | The soil is holding more water than it normally can. The field may be waterlogged. | Check canals and drainage, especially if more rain is coming. |

**Where no growing rice was found** (not yet planted, just transplanted, or already harvested):

| Color | Status | What it means | What to do |
|---|---|---|---|
| 🟤 Light brown | **Dry soil** | The soil is too dry for planting. This is *not* a suffering crop. | Planting may need to wait for rain or irrigation. |
| 🩵 Pale blue-green | **Moist soil** | The soil has enough moisture. | Conditions are better for preparing the land. |

If an unplanted field has too much water, it also appears **blue**. **Gray** means there is no result,
usually because the place is not farmland.

## How is the map made?

1. **We add up the water coming in.** Satellites and weather records estimate the rainfall each day.
2. **We estimate the water going out.** Hot, sunny and windy days dry the soil faster. The type of soil
   and the age of the rice also matter.
3. **We check for irrigation.** In areas served by the National Irrigation Administration (NIA),
   satellites look for signs that fields really received water, such as flooding or green, moist plants.
4. **We color the map.** Each square on the map covers about one hectare and shows the water level at the
   end of the 14 days.

## How can you use it?

**Farmers**
- See whether your area is getting dry, then check your own field.
- Take extra care when rice is forming panicles and flowering. A water shortage then can hurt the harvest
  the most.
- Use the dry soil and moist soil colors to help decide when to plant.

**Communities and irrigators' associations**
- Talk about which areas may need water first when supply is limited.
- Find low areas where canals and drainage may need checking.

**Local government units**
- See which places have the most hectares short of water, and visit those first.
- Compare maps over time to see if conditions are getting better or worse.
- Use the maps to help plan field checks, irrigation support and drought preparation.

## Please remember

- **The map is a guide, not a final answer.** It is a computer estimate. Always check the actual field
  before making a decision. The map alone should not be used to declare a calamity or decide who receives
  aid.
- **It shows the past 14 days, not a forecast.** Heavy rain or irrigation after that can quickly change
  conditions.
- **It shows areas, not small plots.** If your farm is smaller than one hectare, its square also includes
  your neighbors' land.
- **It can miss shortages in irrigated areas.** When clouds block the view, a field in an NIA service area
  is assumed to have water. Tell your irrigators' association or NIA office if water did not arrive.
- **It is made for rice.** A field with another crop, such as corn or vegetables, may appear as dry soil or
  moist soil even though something is growing there.
- **Blue is not a flood warning.** It is about water in the soil. For weather and flood warnings, follow
  PAGASA and your local disaster office.

## Common questions

**The map says red, but my field is wet. Why?**
Trust what you see in the field. Rain can fall on one barangay and miss the next, and the map may not know
about water from your own pump.

**My field is brown on the map. Is my crop dying?**
No. Light brown means the map found no growing rice there and the soil is dry. If you do have a crop, check
it yourself.

**Who can I ask for advice about my field?**
Ask your Municipal or City Agriculture Office. For canal water, ask your irrigators' association or the
nearest NIA office.
