// Depth3D: copia o depth buffer do jogo para uma textura R32F que o add-on Depth3D compartilha com o streamer.
// NAO altera a imagem. Deixe a tecnica "Depth3D" ligada na lista de efeitos do ReShade.
texture Depth3D_Depth : DEPTH;
sampler Depth3D_DepthSampler { Texture = Depth3D_Depth; MagFilter = POINT; MinFilter = POINT; };
texture Depth3D_Out { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = R32F; };

void Depth3D_VS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{
    uv = float2((id == 2) ? 2.0 : 0.0, (id == 1) ? 2.0 : 0.0);
    pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

float Depth3D_PS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    return tex2D(Depth3D_DepthSampler, uv).x;  // depth bruto (o streamer detecta invertido/normal)
}

technique Depth3D < ui_tooltip = "Necessario para o streamer Depth3D: envia o depth buffer ao add-on. Nao altera a imagem."; >
{
    pass
    {
        VertexShader = Depth3D_VS;
        PixelShader = Depth3D_PS;
        RenderTarget = Depth3D_Out;
    }
}
