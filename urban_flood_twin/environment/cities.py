"""Local city lookup with an online fallback for smaller places."""

import unicodedata
from functools import lru_cache

from geonamescache import GeonamesCache

from .location_search import PlaceSearchResult, search_places


def normalized(value):
    letters = unicodedata.normalize("NFKD", value.strip().casefold())
    return "".join(c for c in letters if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def city_index():
    data = GeonamesCache()
    countries = data.get_countries()
    index = {}
    for c in sorted(data.get_cities().values(), key=lambda c: -c["population"]):
        code = c["countrycode"]
        country = countries.get(code, {}).get("name", code)
        city = PlaceSearchResult(c["name"], c["latitude"], c["longitude"], country, "")
        record = (city, (code.casefold(), normalized(country)))
        index.setdefault(normalized(c["name"]), []).append(record)
        for alias in c.get("alternatenames") or []:
            if (
                alias
                and (not alias[0].isascii() or c["population"] >= 100000)
                and normalized(alias) != normalized(c["name"])
            ):
                index.setdefault(normalized(alias), []).append(record)
    return index


def find_places(query):
    if not 2 <= len(query.strip()) <= 120:
        raise ValueError("Enter a place name between 2 and 120 characters.")
    name, _, country = normalized(query).partition(",")
    matches = city_index().get(name.strip(), [])
    hits = dict.fromkeys(
        city for city, filters in matches if not country or country.strip() in filters
    )
    if hits:
        return tuple(hits)[:6]
    return search_places(query)
