"""
countries.py — The 80-country panel: ISO3 codes and regions.

ISO3 codes join sources that spell names differently (IMF "Türkiye, Republic
of", World Bank "Turkiye", our "Turkey"). Regions follow the World Bank's
grouping, with sub-Saharan and North Africa kept together as "Africa" because
the bias analysis compares Africa with the rest of the world.
"""

COUNTRIES = {
    # Africa
    "Algeria": ("DZA", "Africa"), "Angola": ("AGO", "Africa"), "Benin": ("BEN", "Africa"),
    "Botswana": ("BWA", "Africa"), "Burkina Faso": ("BFA", "Africa"),
    "Cameroon": ("CMR", "Africa"), "Cape Verde": ("CPV", "Africa"),
    "Democratic Republic of Congo": ("COD", "Africa"), "Egypt": ("EGY", "Africa"),
    "Ethiopia": ("ETH", "Africa"), "Ghana": ("GHA", "Africa"), "Ivory Coast": ("CIV", "Africa"),
    "Kenya": ("KEN", "Africa"), "Libya": ("LBY", "Africa"), "Mali": ("MLI", "Africa"),
    "Mauritius": ("MUS", "Africa"), "Morocco": ("MAR", "Africa"),
    "Mozambique": ("MOZ", "Africa"), "Namibia": ("NAM", "Africa"), "Nigeria": ("NGA", "Africa"),
    "Rwanda": ("RWA", "Africa"), "Senegal": ("SEN", "Africa"),
    "South Africa": ("ZAF", "Africa"), "Sudan": ("SDN", "Africa"), "Tanzania": ("TZA", "Africa"),
    "Tunisia": ("TUN", "Africa"), "Uganda": ("UGA", "Africa"), "Zambia": ("ZMB", "Africa"),
    "Zimbabwe": ("ZWE", "Africa"),
    # Latin America and the Caribbean
    "Argentina": ("ARG", "Latin America"), "Bolivia": ("BOL", "Latin America"),
    "Brazil": ("BRA", "Latin America"), "Chile": ("CHL", "Latin America"),
    "Colombia": ("COL", "Latin America"), "Costa Rica": ("CRI", "Latin America"),
    "Ecuador": ("ECU", "Latin America"), "Mexico": ("MEX", "Latin America"),
    "Panama": ("PAN", "Latin America"), "Paraguay": ("PRY", "Latin America"),
    "Peru": ("PER", "Latin America"), "Uruguay": ("URY", "Latin America"),
    "Venezuela": ("VEN", "Latin America"),
    # Asia and the Pacific
    "Australia": ("AUS", "Asia-Pacific"), "Bangladesh": ("BGD", "Asia-Pacific"),
    "China": ("CHN", "Asia-Pacific"), "India": ("IND", "Asia-Pacific"),
    "Indonesia": ("IDN", "Asia-Pacific"), "Japan": ("JPN", "Asia-Pacific"),
    "Malaysia": ("MYS", "Asia-Pacific"), "Mongolia": ("MNG", "Asia-Pacific"),
    "New Zealand": ("NZL", "Asia-Pacific"), "Pakistan": ("PAK", "Asia-Pacific"),
    "Philippines": ("PHL", "Asia-Pacific"), "South Korea": ("KOR", "Asia-Pacific"),
    "Sri Lanka": ("LKA", "Asia-Pacific"), "Thailand": ("THA", "Asia-Pacific"),
    "Vietnam": ("VNM", "Asia-Pacific"),
    # Europe and Central Asia
    "Azerbaijan": ("AZE", "Europe & Central Asia"), "Bulgaria": ("BGR", "Europe & Central Asia"),
    "Czech Republic": ("CZE", "Europe & Central Asia"), "France": ("FRA", "Europe & Central Asia"),
    "Georgia": ("GEO", "Europe & Central Asia"), "Germany": ("DEU", "Europe & Central Asia"),
    "Hungary": ("HUN", "Europe & Central Asia"), "Italy": ("ITA", "Europe & Central Asia"),
    "Kazakhstan": ("KAZ", "Europe & Central Asia"), "Poland": ("POL", "Europe & Central Asia"),
    "Romania": ("ROU", "Europe & Central Asia"), "Serbia": ("SRB", "Europe & Central Asia"),
    "Turkey": ("TUR", "Europe & Central Asia"), "Ukraine": ("UKR", "Europe & Central Asia"),
    "United Kingdom": ("GBR", "Europe & Central Asia"),
    # Middle East
    "Bahrain": ("BHR", "Middle East"), "Israel": ("ISR", "Middle East"),
    "Jordan": ("JOR", "Middle East"), "Lebanon": ("LBN", "Middle East"),
    "Saudi Arabia": ("SAU", "Middle East"), "United Arab Emirates": ("ARE", "Middle East"),
    # North America
    "Canada": ("CAN", "North America"), "United States": ("USA", "North America"),
}

ISO3 = {country: code for country, (code, _) in COUNTRIES.items()}
COUNTRY_BY_ISO3 = {code: country for country, code in ISO3.items()}
REGION = {country: region for country, (_, region) in COUNTRIES.items()}

# ISO 3166 two-letter codes, used by the BIS central bankers' speeches.
ISO2 = {
    "Algeria": "DZ", "Angola": "AO", "Benin": "BJ", "Botswana": "BW", "Burkina Faso": "BF",
    "Cameroon": "CM", "Cape Verde": "CV", "Democratic Republic of Congo": "CD", "Egypt": "EG",
    "Ethiopia": "ET", "Ghana": "GH", "Ivory Coast": "CI", "Kenya": "KE", "Libya": "LY",
    "Mali": "ML", "Mauritius": "MU", "Morocco": "MA", "Mozambique": "MZ", "Namibia": "NA",
    "Nigeria": "NG", "Rwanda": "RW", "Senegal": "SN", "South Africa": "ZA", "Sudan": "SD",
    "Tanzania": "TZ", "Tunisia": "TN", "Uganda": "UG", "Zambia": "ZM", "Zimbabwe": "ZW",
    "Argentina": "AR", "Bolivia": "BO", "Brazil": "BR", "Chile": "CL", "Colombia": "CO",
    "Costa Rica": "CR", "Ecuador": "EC", "Mexico": "MX", "Panama": "PA", "Paraguay": "PY",
    "Peru": "PE", "Uruguay": "UY", "Venezuela": "VE",
    "Australia": "AU", "Bangladesh": "BD", "China": "CN", "India": "IN", "Indonesia": "ID",
    "Japan": "JP", "Malaysia": "MY", "Mongolia": "MN", "New Zealand": "NZ", "Pakistan": "PK",
    "Philippines": "PH", "South Korea": "KR", "Sri Lanka": "LK", "Thailand": "TH", "Vietnam": "VN",
    "Azerbaijan": "AZ", "Bulgaria": "BG", "Czech Republic": "CZ", "France": "FR", "Georgia": "GE",
    "Germany": "DE", "Hungary": "HU", "Italy": "IT", "Kazakhstan": "KZ", "Poland": "PL",
    "Romania": "RO", "Serbia": "RS", "Turkey": "TR", "Ukraine": "UA", "United Kingdom": "GB",
    "Bahrain": "BH", "Israel": "IL", "Jordan": "JO", "Lebanon": "LB", "Saudi Arabia": "SA",
    "United Arab Emirates": "AE", "Canada": "CA", "United States": "US",
}

# FIPS 10-4 codes, which GDELT uses for where an event took place.
FIPS = {
    "Algeria": "AG", "Angola": "AO", "Benin": "BN", "Botswana": "BC", "Burkina Faso": "UV",
    "Cameroon": "CM", "Cape Verde": "CV", "Democratic Republic of Congo": "CG", "Egypt": "EG",
    "Ethiopia": "ET", "Ghana": "GH", "Ivory Coast": "IV", "Kenya": "KE", "Libya": "LY",
    "Mali": "ML", "Mauritius": "MP", "Morocco": "MO", "Mozambique": "MZ", "Namibia": "WA",
    "Nigeria": "NI", "Rwanda": "RW", "Senegal": "SG", "South Africa": "SF", "Sudan": "SU",
    "Tanzania": "TZ", "Tunisia": "TS", "Uganda": "UG", "Zambia": "ZA", "Zimbabwe": "ZI",
    "Argentina": "AR", "Bolivia": "BL", "Brazil": "BR", "Chile": "CI", "Colombia": "CO",
    "Costa Rica": "CS", "Ecuador": "EC", "Mexico": "MX", "Panama": "PM", "Paraguay": "PA",
    "Peru": "PE", "Uruguay": "UY", "Venezuela": "VE",
    "Australia": "AS", "Bangladesh": "BG", "China": "CH", "India": "IN", "Indonesia": "ID",
    "Japan": "JA", "Malaysia": "MY", "Mongolia": "MG", "New Zealand": "NZ", "Pakistan": "PK",
    "Philippines": "RP", "South Korea": "KS", "Sri Lanka": "CE", "Thailand": "TH", "Vietnam": "VM",
    "Azerbaijan": "AJ", "Bulgaria": "BU", "Czech Republic": "EZ", "France": "FR", "Georgia": "GG",
    "Germany": "GM", "Hungary": "HU", "Italy": "IT", "Kazakhstan": "KZ", "Poland": "PL",
    "Romania": "RO", "Serbia": "RI", "Turkey": "TU", "Ukraine": "UP", "United Kingdom": "UK",
    "Bahrain": "BA", "Israel": "IS", "Jordan": "JO", "Lebanon": "LE", "Saudi Arabia": "SA",
    "United Arab Emirates": "AE", "Canada": "CA", "United States": "US",
}
