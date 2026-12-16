#include <metal_stdlib>
using namespace metal;

// The Ablation Browser's 3D view (NETWORK_INSIGHT_PLAN.md R9): one instanced
// draw of a unit cube per activation element. Each instance carries its centre,
// edge length and colour (Network3DInstance in Network3DColouring.swift, two
// float4). The fragment stage writes the shaded colour and, to a second
// attachment, the instance's ID + 1 (0 is the background), so a click reads the
// element under the pointer from one pixel of that attachment.

struct Network3DInstance {
    float4 positionAndScale;
    float4 colour;
};

struct Network3DUniforms {
    float4x4 viewProjection;
};

struct Network3DVertexOut {
    float4 position [[position]];
    float3 colour;
    uint instanceID [[flat]];
};

struct Network3DFragmentOut {
    float4 colour [[color(0)]];
    uint instanceID [[color(1)]];
};

// The cube's corners (unit edge, centred) and its 12 triangles, counter-clockwise
// seen from outside; face f uses indices 6f ..< 6f + 6.
constant float3 network3DCorners[8] = {
    float3(-0.5, -0.5, -0.5), float3(0.5, -0.5, -0.5), float3(0.5, 0.5, -0.5), float3(-0.5, 0.5, -0.5),
    float3(-0.5, -0.5, 0.5), float3(0.5, -0.5, 0.5), float3(0.5, 0.5, 0.5), float3(-0.5, 0.5, 0.5)
};

constant ushort network3DIndices[36] = {
    4, 5, 6, 4, 6, 7,   // +z
    1, 0, 3, 1, 3, 2,   // -z
    5, 1, 2, 5, 2, 6,   // +x
    0, 4, 7, 0, 7, 3,   // -x
    7, 6, 2, 7, 2, 3,   // +y
    0, 1, 5, 0, 5, 4    // -y
};

constant float3 network3DNormals[6] = {
    float3(0, 0, 1), float3(0, 0, -1), float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0)
};

vertex Network3DVertexOut network3DVertex(uint vertexID [[vertex_id]],
                                          uint instanceID [[instance_id]],
                                          const device Network3DInstance *instances [[buffer(0)]],
                                          constant Network3DUniforms &uniforms [[buffer(1)]]) {
    Network3DInstance instance = instances[instanceID];
    float3 corner = network3DCorners[network3DIndices[vertexID]];
    float3 world = instance.positionAndScale.xyz + corner * instance.positionAndScale.w;
    // A fixed light from the upper front; faces away from it keep 60 % so no
    // face turns black and every colour stays readable.
    float3 light = normalize(float3(0.35, 0.8, 0.5));
    float shade = 0.6 + 0.4 * max(0.0, dot(network3DNormals[vertexID / 6], light));
    Network3DVertexOut out;
    out.position = uniforms.viewProjection * float4(world, 1.0);
    out.colour = instance.colour.rgb * shade;
    out.instanceID = instanceID;
    return out;
}

fragment Network3DFragmentOut network3DFragment(Network3DVertexOut in [[stage_in]]) {
    Network3DFragmentOut out;
    out.colour = float4(in.colour, 1.0);
    out.instanceID = in.instanceID + 1;
    return out;
}
