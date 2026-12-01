// Depth3D: expoe o depth buffer do jogo para o add-on Depth3D. NAO altera a imagem.
// Deixe a tecnica "Depth3D" ligada na lista de efeitos do ReShade.
texture Depth3D_Depth : DEPTH;
sampler Depth3D_DepthSampler { Texture = Depth3D_Depth; };
texture Depth3D_Dummy { Width = 1; Height = 1; Format = R8; };

void Depth3D_VS(in uint id : SV_VertexID, out float4 pos : SV_Position)
{
    float2 t = float2((id == 2) ? 2.0 : 0.0, (id == 1) ? 2.0 : 0.0);
    pos = float4(t * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

float Depth3D_PS(float4 pos : SV_Position) : SV_Target
{
    return tex2D(Depth3D_DepthSampler, float2(0.5, 0.5)).x;
}

technique Depth3D < ui_tooltip = "Necessario para o streamer Depth3D: envia o depth buffer ao add-on. Nao altera a imagem."; >
{
    pass
    {
        VertexShader = Depth3D_VS;
        PixelShader = Depth3D_PS;
        RenderTarget = Depth3D_Dummy;
    }
}
