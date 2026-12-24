"""Print a summary of the bundled synthetic sample city."""

from urban_flood_twin import generate_synthetic_city


def main() -> None:
    city = generate_synthetic_city()
    print("Urban Flood Twin sample city")
    print(f"Grid: {city.elevation_m.shape[0]} x {city.elevation_m.shape[1]} cells")
    print(f"Cell size: {city.cell_size_m:g} m")
    print(f"Buildings: {len(city.buildings)}")
    print(f"Road intersections: {city.road_network.number_of_nodes()}")
    print(f"Road segments: {city.road_network.number_of_edges()}")
    print(f"Drainage inlets: {len(city.drainage_inlets)}")
    print(
        "Elevation range: "
        f"{city.elevation_m.min():.2f}-{city.elevation_m.max():.2f} m"
    )


if __name__ == "__main__":
    main()
