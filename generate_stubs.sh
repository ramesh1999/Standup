#!/bin/bash

# Generate Python gRPC stubs from protobuf definitions

PROTO_DIR="proto"
OUTPUT_DIR="grpc_server/generated"

echo "Generating Python gRPC stubs..."

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Generate stubs for streaming service
python -m grpc_tools.protoc \
    --proto_path="$PROTO_DIR" \
    --python_out="$OUTPUT_DIR" \
    --grpc_python_out="$OUTPUT_DIR" \
    "$PROTO_DIR/streaming_service.proto"

# Generate stubs for job management service
python -m grpc_tools.protoc \
    --proto_path="$PROTO_DIR" \
    --python_out="$OUTPUT_DIR" \
    --grpc_python_out="$OUTPUT_DIR" \
    "$PROTO_DIR/job_management.proto"

echo "Generated gRPC stubs in $OUTPUT_DIR"