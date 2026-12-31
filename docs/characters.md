# Characters

English | [日本語](characters_ja-JP.md)

The looks, internal names, and stages of the player ship, wingmen, enemies, bosses, and ships of the fleet. For their behavior and HP, see chapters 4 and 5 of the [specification](specification.md) (Japanese), and for their design, sections 2.6 and 2.7.

- **Internal name**: the value that tells the kinds apart in the code. Each section says which attribute holds it.
- **Model**: the name of the `.model` file in `src/dswarm/assets/`. Some differ from the internal name.
- **Images**: each character by itself, drawn as in the game but without fog. The thin lines around the enemies are guide lines that also appear in the game. The images are not to scale.
- **Order of the stages**: Space → Asteroids → Moon → Fleet → Planet → Stronghold (`space`, `asteroid`, `moon`, `fleet`, `planet`, and `stronghold` in the code). The game shows Space as Borderline and Planet as Dawn.

## Player Ship and Wingmen

The internal names are attributes of `GameWorld`.

| Image | Internal name | Name | Stages | Model |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/player.png" width="200" alt="Player ship"> | `player` | Player ship | All | `player` |
| <img src="characters/wingman.png" width="200" alt="Wingman"> | `wingmen` | Wingman | All | `wingman` |

When the player ship is shot down, `player_wreck` takes its place. It has the same shape, and its nose with the cockpit stays in one piece.

### Friendly Carrier (Opening)

| Image | Model | Features |
| :-: | :-- | :-- |
| <img src="characters/hex_carrier.png" width="200" alt="Carrier shaped like a hexagonal prism"> | `hex_carrier` | A carrier built in haste from scarce resources. Three decks extend forward from every other side of its hexagonal drum. The other three sides are bare frames with tanks and containers attached. The top of each deck has numbered box-shaped elevators and catapults whose clamps hold the ships by the wings. The underside has a landing strip and hangar hatches. |

## Regular Enemies

The internal name is `Enemy.kind`. `tank` and `springer` are the subclasses `MoonTank` and `SpringTrap`, which have state of their own.

| Image | Internal name | Name | Stages | Model |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/fighter.png" width="200" alt="Squadron fighter (from the left or right)"> | `flank` | Squadron fighter (from the left or right) | All | `fighter` |
| <img src="characters/fighter.png" width="200" alt="Squadron fighter (from above or below)"> | `swoop` | Squadron fighter (from above or below) | Space, Asteroids, Moon, Fleet, Planet | `fighter` |
| <img src="characters/chain.png" width="200" alt="Small fighter flying in a line"> | `chain` | Small fighter flying in a line | Space, Asteroids, Fleet | `chain` |
| <img src="characters/charger.png" width="200" alt="Charging enemy"> | `charger` | Charging enemy | Space, Asteroids, Fleet | `charger` |
| <img src="characters/spiral.png" width="200" alt="Ring moving in a spiral"> | `spiral` | Ring moving in a spiral. Upgrades your missiles when shot down | Space, Asteroids, Moon, Fleet, Planet | `spiral` |
| <img src="characters/crab.png" width="200" alt="Crab"> | `crab` | Crab | Asteroids, Fleet | `crab` |
| <img src="characters/tank.png" width="200" alt="Many-legged moon tank"> | `tank` | Many-legged moon tank | Moon | `tank` |
| <img src="characters/infantry.png" width="200" alt="Rooftop infantry robot"> | `infantry` | Rooftop infantry robot | Moon | `infantry` |
| <img src="characters/springer.png" width="200" alt="Bellows gas bag (a trap that leaps at ships passing above)"> | `springer` | Bellows gas bag (a trap that leaps at ships passing above) | Moon | `springer` |
| <img src="characters/hatch_drone.png" width="200" alt="Small fighter"> | `hatch_drone` | Small fighter | Fleet | `hatch_drone` |
| <img src="characters/repair_bot.png" width="200" alt="Repair robot (unarmed)"> | `repair_bot` | Repair robot (unarmed) | Fleet | `repair_bot` |
| <img src="characters/bomber.png" width="200" alt="Bomber"> | `bomber` | Bomber | Planet | `bomber` |
| <img src="characters/howitzer.png" width="200" alt="Self-propelled howitzer"> | `howitzer` | Self-propelled howitzer | Planet | `howitzer` |
| <img src="characters/hatch_drone.png" width="200" alt="Small fighter lying in ambush or shooting from behind pillars"> | `sentry` | Small fighter lying in ambush or shooting from behind pillars | Stronghold | `hatch_drone` |

The code still has `choke` and `ambush`, which both use `fighter`, but they do not appear in any stage now.

## Turrets and Beacons

These are data classes separate from `Enemy`, without a `kind`. The internal name column gives the class and the attributes that tell them apart.

| Image | Internal name | Name | Stages | Model |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/turret.png" width="200" alt="Gun turret (single barrel)"> | `StationTurret` | Gun turret (single barrel) | Fleet, Planet, Stronghold | `turret` |
| <img src="characters/small_turret.png" width="200" alt="Small turret (on the inner walls of the split ship)"> | `StationTurret`<br>`is_cut_turret` | Small turret (on the inner walls of the split ship) | Fleet | `small_turret` |
| <img src="characters/crossfire_turret.png" width="200" alt="Heavy turret that sweeps the roads through the split ship (with a reddish tint)"> | `StationTurret`<br>`is_crossfire` | Heavy turret that sweeps the roads through the split ship (with a reddish tint) | Fleet | `heavy_turret` |
| <img src="characters/heavy_turret.png" width="200" alt="Heavy turret (three barrels)"> | `StationTurret`<br>`is_heavy` | Heavy turret (three barrels) | Fleet | `heavy_turret` |
| <img src="characters/beacon.png" width="200" alt="Beacon (with an orange tint if launched by the boss)"> | `Beacon` | Beacon (with an orange tint if launched by the boss) | Space | `beacon` |

## Bosses

The internal name is `DomeBoss.kind`. All three bosses of the stronghold are `dome`, told apart by `layer_index`.

| Image | Internal name | Name | Stages | Model |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/boss.png" width="200" alt="BEACON CARRIER"> | `beacon_carrier` | `BEACON CARRIER` | Space | `boss` |
| <img src="characters/asteroid_mining.png" width="200" alt="MINING ASTEROID"> | `asteroid_mining` | `MINING ASTEROID` | Asteroids | `mining_robot`, `mass_driver` (the asteroid is generated by the code) |
| <img src="characters/moon_tower.png" width="200" alt="LASER TOWER"> | `moon_tower` | `LASER TOWER` | Moon | `moon_tower` and the parts below |
| <img src="characters/leech.png" width="200" alt="HULL LEECH"> | `hull_parasite` | `HULL LEECH` | Fleet | `leech` |
| <img src="characters/siege_fortress.png" width="200" alt="SIEGE MORTAR"> | `siege_mortar` | `SIEGE MORTAR` | Planet | `siege_fortress`, `siege_core`, `siege_shutters` and the parts below |
| <img src="characters/warden.png" width="200" alt="WARDEN SENTINEL (layer 1)"> | `dome`<br>`layer_index` = 0 | `WARDEN SENTINEL` (layer 1) | Stronghold | `warden` |
| <img src="characters/crusher.png" width="200" alt="CRIMSON CRUSHER (layer 2)"> | `dome`<br>`layer_index` = 1 | `CRIMSON CRUSHER` (layer 2) | Stronghold | `crusher` |
| <img src="characters/overmind.png" width="200" alt="OVERMIND CORE (layer 3)"> | `dome`<br>`layer_index` = 2 | `OVERMIND CORE` (layer 3) | Stronghold | `overmind` |

## Boss Parts

The internal name is `BossPod.pod_kind`. Only the core of the fortress is not a part, but the `siege_mortar` boss itself.

| Image | Internal name | Name | Stages | Model |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/generator.png" width="200" alt="Barrier generator"> | `barrier_gen` | Barrier generator | Space, Asteroids, Moon | `generator` |
| <img src="characters/mining_robot.png" width="200" alt="Mining robot"> | `mining_robot` | Mining robot | Asteroids | `mining_robot` |
| <img src="characters/mass_driver.png" width="200" alt="Mass driver"> | `mass_driver` | Mass driver | Asteroids | `mass_driver` |
| <img src="characters/tower_panel.png" width="200" alt="Armor panel"> | `tower_panel` | Armor panel | Moon | `tower_panel` |
| <img src="characters/tower_pillar.png" width="200" alt="Support pillar"> | `tower_pillar` | Support pillar | Moon | `tower_pillar` |
| <img src="characters/laser_cannon.png" width="200" alt="Laser cannon"> | `laser_cannon` | Laser cannon | Moon | `laser_cannon` |
| <img src="characters/siege_mortar.png" width="200" alt="Mortar"> | `mortar` | Mortar | Planet | `siege_mortar` |
| <img src="characters/siege_reserve.png" width="200" alt="Reserve mortar (on a lift)"> | `reserve_mortar` | Reserve mortar (on a lift) | Planet | `siege_reserve` |
| <img src="characters/siege_core.png" width="200" alt="Core of the fortress (appears when the armor sinks)"> | (the boss itself) | Core of the fortress (appears when the armor sinks) | Planet | `siege_core` |
| <img src="characters/boss_pod.png" width="200" alt="Pod"> | `pod` | Pod | Stronghold | `boss_pod` |

## Ships of the Fleet

The ships themselves cannot be destroyed. The internal name is `StationCylinder.ship_type`. The ship that splits into four is told apart by `is_splittable`.

| Image | Internal name | Name | Stages | Model |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/gunship.png" width="200" alt="Gunship"> | `gunship` | Gunship | Fleet | `gunship` |
| <img src="characters/repair_ship.png" width="200" alt="Repair ship"> | `repair_ship` | Repair ship | Fleet | `repair_ship` |
| <img src="characters/mining_ship.png" width="200" alt="Mining ship"> | `mining_ship` | Mining ship | Fleet | `mining_ship` |
| <img src="characters/carrier.png" width="200" alt="Aircraft carrier"> | `carrier` | Aircraft carrier | Fleet | `carrier` |
| <img src="characters/ironclad.png" width="200" alt="Ironclad"> | `ironclad` | Ironclad | Fleet | `ironclad` |
| <img src="characters/split_ship.png" width="200" alt="Ship that splits into four"> | `is_splittable` | Ship that splits into four | Fleet | `split_wedge` |

## Updating the Images

After changing a model, save all images again with this command:

```bash
env -u WAYLAND_DISPLAY xvfb-run -a -s "-screen 0 1280x720x24" hatch run capture catalog docs/characters
```

When adding a kind, also add it to `CATALOG_MODELS` in `tools/capture.py` and to the tables here and in the [Japanese version](characters_ja-JP.md).
