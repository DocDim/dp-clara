from src.dp_clara.schema import NumericBound,CategoricalDomain,PublicSchema

def test_public_schema_json_has_declared_bounds():
    s=PublicSchema((NumericBound("age",18,75,True),),(CategoricalDomain("sex",("Female","Male")),))
    payload=s.to_json()
    assert '"age"' in payload and '"Male"' in payload
