// A store to a `[format(...)]` RWTexture1DArray / RWTexture2DArray whose format differs from the
// element type must reach the GPU as a PTX formatted array store (`sust.p.a1d` / `sust.p.a2d`),
// with the layer index as the first coordinate. CUDA's C++ API has no formatted layered write, so
// the CUDA prelude implements `surf{1D,2D}Layeredwrite_convert` with inline PTX.

//TEST:SIMPLE(filecheck=CUDA): -target cuda -entry computeMain -stage compute -line-directive-mode none
//TEST:SIMPLE(filecheck=PTX): -target ptx -entry computeMain -stage compute
//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=BUF): -cuda -compute -output-using-type -shaderobj

// Between them the two shapes cover each value width (1, 2, 4) with both float and integer data.

//TEST_INPUT: RWTexture1D(format=RGBA8Unorm, size=4, content=zero, arrayLength=2, mipMaps=1):name array1D_4
[format("rgba8")]
RWTexture1DArray<float4> array1D_4;

//TEST_INPUT: RWTexture1D(format=RG8Sint, size=4, content=zero, arrayLength=2, mipMaps=1):name array1D_2
[format("rg8i")]
RWTexture1DArray<int2> array1D_2;

//TEST_INPUT: RWTexture1D(format=R8Uint, size=4, content=zero, arrayLength=2, mipMaps=1):name array1D_1
[format("r8ui")]
RWTexture1DArray<uint> array1D_1;

//TEST_INPUT: RWTexture2D(format=RGBA16Uint, size=4, content=zero, arrayLength=2, mipMaps=1):name array2D_4
[format("rgba16ui")]
RWTexture2DArray<uint4> array2D_4;

//TEST_INPUT: RWTexture2D(format=RG16Float, size=4, content=zero, arrayLength=2, mipMaps=1):name array2D_2
[format("rg16f")]
RWTexture2DArray<float2> array2D_2;

//TEST_INPUT: RWTexture2D(format=R16Float, size=4, content=zero, arrayLength=2, mipMaps=1):name array2D_1
[format("r16f")]
RWTexture2DArray<float> array2D_1;

//TEST_INPUT: ubuffer(data=[0], stride=4):out,name outputBuffer
RWStructuredBuffer<uint> outputBuffer;

// CUDA: surf1DLayeredwrite_convert<float4 >
// CUDA: surf1DLayeredwrite_convert<int2 >
// CUDA: surf1DLayeredwrite_convert<uint>
// CUDA: surf2DLayeredwrite_convert<uint4 >
// CUDA: surf2DLayeredwrite_convert<float2 >
// CUDA: surf2DLayeredwrite_convert<float>

// PTX-DAG: mov.{{[a-z0-9]+}} [[X:%[a-z]+[0-9]+]], %tid.x;
// PTX-DAG: mov.{{[a-z0-9]+}} [[Y:%[a-z]+[0-9]+]], %tid.y;
// PTX-DAG: mov.{{[a-z0-9]+}} [[L:%[a-z]+[0-9]+]], %tid.z;
// PTX-DAG: sust.p.a1d.v4.b32.zero [%{{[a-z]+[0-9]+}}, {[[L]], [[X]]}], {%{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}};
// PTX-DAG: sust.p.a1d.v2.b32.zero [%{{[a-z]+[0-9]+}}, {[[L]], [[X]]}], {%{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}};
// PTX-DAG: sust.p.a1d.b32.zero [%{{[a-z]+[0-9]+}}, {[[L]], [[X]]}], {%{{[a-z]+[0-9]+}}};
// PTX-DAG: sust.p.a2d.v4.b32.zero [%{{[a-z]+[0-9]+}}, {[[L]], [[X]], [[Y]], [[Y]]}], {%{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}};
// PTX-DAG: sust.p.a2d.v2.b32.zero [%{{[a-z]+[0-9]+}}, {[[L]], [[X]], [[Y]], [[Y]]}], {%{{[a-z]+[0-9]+}}, %{{[a-z]+[0-9]+}}};
// PTX-DAG: sust.p.a2d.b32.zero [%{{[a-z]+[0-9]+}}, {[[L]], [[X]], [[Y]], [[Y]]}], {%{{[a-z]+[0-9]+}}};

[numthreads(4, 4, 2)]
void computeMain(uint3 tid: SV_GroupThreadID)
{
    float v = tid.x * 0.25;
    array1D_4[uint2(tid.x, tid.z)] = float4(v, 0.5, 0.75, 1.0);
    array1D_2[uint2(tid.x, tid.z)] = int2(tid.x, -1);
    array1D_1[uint2(tid.x, tid.z)] = tid.x + 1;
    array2D_4[tid] = uint4(tid, 7);
    array2D_2[tid] = float2(v, 0.5);
    array2D_1[tid] = v;

    // slang-test cannot read textures back, so this run shows only that the driver's PTX JIT
    // accepts the formatted array stores and that the kernel completes.
    if (all(tid == 0))
        outputBuffer[0] = 1;
    // BUF: 1
}
