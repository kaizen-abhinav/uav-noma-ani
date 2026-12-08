function net = build_deepsic_network(nSyms, nInCh, bitsPerSym)
if isstruct(nSyms)
    p_in = nSyms;
    nSyms = p_in.nSyms;
    if nargin < 2 || isempty(nInCh), nInCh = 7; end
    if nargin < 3 || isempty(bitsPerSym), bitsPerSym = 2; end
end
    if nargin < 1, nSyms = 160; end
    if nargin < 2, nInCh = 7; end
    if nargin < 3, bitsPerSym = 2; end

    lgraph = layerGraph();
    lgraph = addLayers(lgraph, [
        imageInputLayer([1 nSyms nInCh], 'Normalization', 'none', 'Name', 'iq_in')
        convolution2dLayer([1 5], 64, 'Padding', 'same', 'Name', 'stem_conv')
        leakyReluLayer(0.1, 'Name', 'stem_act')]);

    % Stage 1: Dilated 1D-ResNet + SE for User 1 Distortion & Interference Recovery
    lgraph = add_res_se_block(lgraph, 'stem_act', 's1_b1', 64, 1);
    lgraph = add_res_se_block(lgraph, 's1_b1_out', 's1_b2', 64, 2);
    lgraph = add_res_se_block(lgraph, 's1_b2_out', 's1_b3', 64, 4);

    lgraph = addLayers(lgraph, [
        convolution2dLayer([1 1], bitsPerSym, 'Padding', 'same', 'Name', 'u1_logits')
        sigmoidLayer('Name', 'u1_probs')]);
    lgraph = connectLayers(lgraph, 's1_b3_out', 'u1_logits');

    % Stage 2: Soft-SIC Fusion + Dilated 1D-ResNet + SE for User 2 Joint Demodulation
    lgraph = addLayers(lgraph, depthConcatenationLayer(3, 'Name', 'sic_concat'));
    lgraph = connectLayers(lgraph, 'iq_in', 'sic_concat/in1');
    lgraph = connectLayers(lgraph, 's1_b3_out', 'sic_concat/in2');
    lgraph = connectLayers(lgraph, 'u1_probs', 'sic_concat/in3');

    lgraph = addLayers(lgraph, [
        convolution2dLayer([1 3], 96, 'Padding', 'same', 'Name', 's2_proj')
        leakyReluLayer(0.1, 'Name', 's2_proj_act')]);
    lgraph = connectLayers(lgraph, 'sic_concat', 's2_proj');

    lgraph = add_res_se_block(lgraph, 's2_proj_act', 's2_b1', 96, 1);
    lgraph = add_res_se_block(lgraph, 's2_b1_out', 's2_b2', 96, 2);
    lgraph = add_res_se_block(lgraph, 's2_b2_out', 's2_b3', 96, 4);
    lgraph = add_res_se_block(lgraph, 's2_b3_out', 's2_b4', 96, 8);

    lgraph = addLayers(lgraph, [
        convolution2dLayer([1 1], bitsPerSym, 'Padding', 'same', 'Name', 'u2_logits')
        sigmoidLayer('Name', 'u2_probs')]);
    lgraph = connectLayers(lgraph, 's2_b4_out', 'u2_logits');

    lgraph = addLayers(lgraph, depthConcatenationLayer(2, 'Name', 'bits_out'));
    lgraph = connectLayers(lgraph, 'u1_probs', 'bits_out/in1');
    lgraph = connectLayers(lgraph, 'u2_probs', 'bits_out/in2');

    net = dlnetwork(lgraph);
end

function lgraph = add_res_se_block(lgraph, inName, prefix, ch, dil)
    rCh = max(16, ch / 4);
    mainBranch = [
        convolution2dLayer([1 5], ch, 'Padding', 'same', 'DilationFactor', [1 dil], 'Name', [prefix '_c1'])
        leakyReluLayer(0.1, 'Name', [prefix '_a1'])
        convolution2dLayer([1 5], ch, 'Padding', 'same', 'DilationFactor', [1 dil], 'Name', [prefix '_c2'])];
    seBranch = [
        globalAveragePooling2dLayer('Name', [prefix '_gap'])
        convolution2dLayer([1 1], rCh, 'Name', [prefix '_se1'])
        reluLayer('Name', [prefix '_se_relu'])
        convolution2dLayer([1 1], ch, 'Name', [prefix '_se2'])
        sigmoidLayer('Name', [prefix '_se_sig'])];
    lgraph = addLayers(lgraph, mainBranch);
    lgraph = addLayers(lgraph, seBranch);
    lgraph = addLayers(lgraph, multiplicationLayer(2, 'Name', [prefix '_scale']));
    lgraph = addLayers(lgraph, additionLayer(2, 'Name', [prefix '_add']));
    lgraph = addLayers(lgraph, leakyReluLayer(0.1, 'Name', [prefix '_out']));
    lgraph = connectLayers(lgraph, inName, [prefix '_c1']);
    lgraph = connectLayers(lgraph, [prefix '_c2'], [prefix '_gap']);
    lgraph = connectLayers(lgraph, [prefix '_c2'], [prefix '_scale/in1']);
    lgraph = connectLayers(lgraph, [prefix '_se_sig'], [prefix '_scale/in2']);
    lgraph = connectLayers(lgraph, [prefix '_scale'], [prefix '_add/in1']);
    lgraph = connectLayers(lgraph, inName, [prefix '_add/in2']);
    lgraph = connectLayers(lgraph, [prefix '_add'], [prefix '_out']);
end
