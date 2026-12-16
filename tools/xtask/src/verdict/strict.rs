//! Derived structs reject duplicate fields, but a nested map or JSON
//! value would silently replace an earlier entry. Check the original
//! bytes first, including escaped spellings of the same decoded key.
use serde::de::{
    DeserializeOwned, DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor,
};
use std::{collections::BTreeSet, fmt};

struct Unique;

impl<'de> DeserializeSeed<'de> for Unique {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for Unique {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON with distinct keys in each object")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut keys = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key) {
                return Err(A::Error::custom("duplicate JSON key"));
            }
            map.next_value_seed(Unique)?;
        }
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Unique)?.is_some() {}
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
}

pub(super) fn decode<T: DeserializeOwned>(bytes: &[u8]) -> serde_json::Result<T> {
    Unique.deserialize(&mut serde_json::Deserializer::from_slice(bytes))?;
    serde_json::from_slice(bytes)
}

#[test]
fn distinct_dynamic_names_are_required_even_inside_optional_sections() {
    use serde_json::Value;
    for bad in [
        br#"{"loaded":{"a.so":null,"a.so":{}}}"#.as_slice(),
        br#"{"files":{"a":-1,"\u0061":0}}"#,
        br#"[{"recovery":{"observations":[{"visible":false,"visible":true}]}}]"#,
    ] {
        assert!(decode::<Value>(bad).is_err());
    }
    let ok = br#"[{"x":false,"y":null},{"x":[1,-2,3.5],"y":"ok"}]"#;
    assert_eq!(
        decode::<Value>(ok).unwrap(),
        serde_json::from_slice::<Value>(ok).unwrap()
    );
}
