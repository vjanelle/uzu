use std::{collections::BTreeMap, fmt, fs, io::Read, path::Path};

use serde::{
    Deserialize, Deserializer,
    de::{DeserializeSeed, Error, MapAccess, Visitor},
};
use serde_json::Value;

pub(super) fn read_file(
    path: &Path,
    limit: u64,
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() as u64 > limit {
        return Err(format!("File exceeds {limit} bytes"));
    }
    Ok(bytes)
}

// Reject repeated tensor names and configuration keys. Value alone keeps the last occurrence.
pub(super) fn object(
    bytes: &[u8],
    header: bool,
) -> Result<serde_json::Map<String, Value>, String> {
    struct Unique {
        header: bool,
        metadata: bool,
    }
    impl<'de> DeserializeSeed<'de> for Unique {
        type Value = serde_json::Map<String, Value>;
        fn deserialize<D: Deserializer<'de>>(
            self,
            parser: D,
        ) -> Result<Self::Value, D::Error> {
            if self.metadata {
                parser.deserialize_any(self)
            } else {
                parser.deserialize_map(self)
            }
        }
    }
    impl<'de> Visitor<'de> for Unique {
        type Value = serde_json::Map<String, Value>;
        fn expecting(
            &self,
            f: &mut fmt::Formatter<'_>,
        ) -> fmt::Result {
            f.write_str("a JSON object")
        }
        // Rapid-MLX writes a null metadata entry.
        fn visit_unit<E: Error>(self) -> Result<Self::Value, E> {
            Ok(serde_json::Map::new())
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut result = serde_json::Map::new();
            while let Some(name) = map.next_key::<String>()? {
                let value = if self.header {
                    // Check keys before Value can discard duplicates.
                    let fields = map
                        .next_value_seed(Unique {
                            header: false,
                            metadata: name == "__metadata__",
                        })
                        .map_err(|e| A::Error::custom(format!("{name}: {e}")))?;
                    Value::Object(fields)
                } else {
                    map.next_value()?
                };
                if result.insert(name.clone(), value).is_some() {
                    return Err(A::Error::custom(format!("Duplicate key {name}")));
                }
            }
            Ok(result)
        }
    }
    let mut parser = serde_json::Deserializer::from_slice(bytes);
    let values = parser
        .deserialize_map(Unique {
            header,
            metadata: false,
        })
        .map_err(|e| e.to_string())?;
    parser.end().map_err(|e| e.to_string())?;
    Ok(values)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    shape: [usize; 2],
    dtype: String,
    data_offsets: [usize; 2],
}

pub(super) struct AdapterTensors<'a> {
    tensors: serde_json::Map<String, Value>,
    data: &'a [u8],
    spans: Vec<(usize, usize, String)>,
}

impl<'a> AdapterTensors<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, String> {
        let (size, contents) = bytes.split_first_chunk::<8>().ok_or("Missing safetensors header")?;
        let length = usize::try_from(u64::from_le_bytes(*size)).map_err(|_| "Invalid header length")?;
        let (header, data) = contents.split_at_checked(length).ok_or("Invalid header length")?;
        let mut tensors = object(header, true)?;
        if let Some(meta) = tensors.remove("__metadata__") {
            serde_json::from_value::<BTreeMap<String, String>>(meta)
                .map_err(|e| format!("Invalid __metadata__: {e}"))?;
        }

        Ok(Self {
            tensors,
            data,
            spans: Vec::new(),
        })
    }

    pub fn take(
        &mut self,
        name: &str,
        shape: [usize; 2],
        dtype: &str,
    ) -> Result<&'a [u8], String> {
        let value = self.tensors.remove(name).ok_or_else(|| format!("Missing tensor {name}"))?;
        let tensor: Tensor = serde_json::from_value(value).map_err(|e| format!("{name}: {e}"))?;
        if tensor.dtype != dtype || tensor.shape != shape {
            return Err(format!("Expected {name} to be {dtype} with shape {shape:?}"));
        }
        let size = match dtype {
            "BF16" => 2,
            "F32" => 4,
            _ => unreachable!(),
        };
        let [start, end] = tensor.data_offsets;
        let slice = self
            .data
            .get(start..end)
            .filter(|s| s.len() == shape[0] * shape[1] * size)
            .ok_or_else(|| format!("Invalid data_offsets for {name}"))?;
        self.spans.push((start, end, name.to_owned()));
        Ok(slice)
    }

    pub fn finish(self) -> Result<(), String> {
        let Self {
            tensors,
            data,
            mut spans,
        } = self;
        if let Some(name) = tensors.keys().next() {
            return Err(format!("Unexpected tensor {name}"));
        }
        spans.sort_unstable();
        let mut offset = 0;
        for (start, end, name) in spans {
            if start != offset {
                return Err(format!("Overlapping or missing data before {name}"));
            }
            offset = end;
        }
        if offset != data.len() {
            return Err("Unexpected trailing data".into());
        }
        Ok(())
    }
}
