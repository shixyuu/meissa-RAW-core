#![cfg(feature = "onnx")]
#![allow(dead_code)]

use std::path::Path;

use prost::Message;
use tract_onnx::pb::tensor_proto::DataType;
use tract_onnx::pb::tensor_shape_proto::{dimension, Dimension};
use tract_onnx::pb::type_proto::{Tensor as TypeTensor, Value as TypeValue};
use tract_onnx::pb::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    TensorShapeProto, TypeProto, ValueInfoProto,
};

fn make_tensor_value_info(name: &str, dims: &[Option<i64>]) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            value: Some(TypeValue::TensorType(TypeTensor {
                elem_type: DataType::Float as i32,
                shape: Some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|d| Dimension {
                            value: d.map(dimension::Value::DimValue),
                            denotation: String::new(),
                        })
                        .collect(),
                }),
            })),
            denotation: String::new(),
        }),
        doc_string: String::new(),
    }
}

fn make_float_tensor(name: &str, dims: &[i64], data: &[f32]) -> TensorProto {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    TensorProto {
        dims: dims.to_vec(),
        data_type: DataType::Float as i32,
        name: name.to_string(),
        raw_data: raw,
        ..Default::default()
    }
}

fn attr_ints(name: &str, ints: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 7, // INTS
        ints,
        ..Default::default()
    }
}

fn attr_int(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 2, // INT
        i,
        ..Default::default()
    }
}

fn attr_string(name: &str, s: &str) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 3, // STRING
        s: s.as_bytes().to_vec(),
        ..Default::default()
    }
}

/// Emits a valid ONNX opset-13 model: `[1, 4, H, W] -> Conv(3x3 smoothing, pad=1) -> [1, 4, H, W]`.
pub fn write_conv_bayer_denoise_onnx(path: &Path) -> std::io::Result<()> {
    // Depthwise-style 4x4x3x3 box-average smoothing kernel (uniform 1/9 on diagonal channels).
    let mut weights = vec![0.0_f32; 4 * 4 * 3 * 3];
    for c in 0..4 {
        for ky in 0..3 {
            for kx in 0..3 {
                weights[((c * 4 + c) * 3 + ky) * 3 + kx] = 1.0 / 9.0;
            }
        }
    }

    let conv = NodeProto {
        input: vec!["input".to_string(), "W".to_string()],
        output: vec!["output".to_string()],
        name: "smooth_conv".to_string(),
        op_type: "Conv".to_string(),
        attribute: vec![
            attr_ints("kernel_shape", vec![3, 3]),
            attr_ints("pads", vec![1, 1, 1, 1]),
        ],
        ..Default::default()
    };

    let model = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "meissa-test".to_string(),
        graph: Some(GraphProto {
            name: "bayer_denoise_test".to_string(),
            node: vec![conv],
            initializer: vec![make_float_tensor("W", &[4, 4, 3, 3], &weights)],
            input: vec![make_tensor_value_info("input", &[Some(1), Some(4), None, None])],
            output: vec![make_tensor_value_info("output", &[Some(1), Some(4), None, None])],
            ..Default::default()
        }),
        ..Default::default()
    };

    std::fs::write(path, model.encode_to_vec())
}

/// Emits a valid ONNX opset-13 joint demosaic model:
/// `[1, 5, H, W]` (`[R, G1, G2, B, sigma]`) -> `Conv(1x1, 5->12)` -> `DepthToSpace(2, DCR)` -> `[1, 3, 2H, 2W]`.
pub fn write_joint_demosaic_onnx(path: &Path) -> std::io::Result<()> {
    let mut weights = vec![0.0_f32; 12 * 5];
    for sub in 0..4 {
        // DCR order: (sub * 3 + c) maps to output channel c at subpixel (sub/2, sub%2).
        let r_out = sub * 3;
        let g_out = sub * 3 + 1;
        let b_out = sub * 3 + 2;
        weights[r_out * 5] = 1.0; // R from ch 0
        weights[g_out * 5 + 1] = 0.5; // G from 0.5*(G1 + G2)
        weights[g_out * 5 + 2] = 0.5;
        weights[b_out * 5 + 3] = 1.0; // B from ch 3
        // ch 4 (sigma) intentionally has 0 weight so output matches exact RGB.
    }

    let conv = NodeProto {
        input: vec!["input".to_string(), "W".to_string()],
        output: vec!["feat".to_string()],
        name: "joint_conv".to_string(),
        op_type: "Conv".to_string(),
        attribute: vec![attr_ints("kernel_shape", vec![1, 1])],
        ..Default::default()
    };

    let d2s = NodeProto {
        input: vec!["feat".to_string()],
        output: vec!["output".to_string()],
        name: "d2s".to_string(),
        op_type: "DepthToSpace".to_string(),
        attribute: vec![attr_int("blocksize", 2), attr_string("mode", "DCR")],
        ..Default::default()
    };

    let model = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "meissa-test".to_string(),
        graph: Some(GraphProto {
            name: "joint_demosaic_test".to_string(),
            node: vec![conv, d2s],
            initializer: vec![make_float_tensor("W", &[12, 5, 1, 1], &weights)],
            input: vec![make_tensor_value_info("input", &[Some(1), Some(5), None, None])],
            output: vec![make_tensor_value_info("output", &[Some(1), Some(3), None, None])],
            ..Default::default()
        }),
        ..Default::default()
    };

    std::fs::write(path, model.encode_to_vec())
}
