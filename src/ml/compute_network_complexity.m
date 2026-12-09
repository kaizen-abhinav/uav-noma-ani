function info = compute_network_complexity(net)
% COMPUTE_NETWORK_COMPLEXITY Programmatically computes exact learnable parameter
% count, memory footprint (FP32/FP16), MACs, and FLOPs by inspecting net.Layers
% and net.Connections with exact tensor shapes from the dlnetwork graph.

    layers = net.Layers;
    conns  = net.Connections;

    % Exact learnable parameters from net.Learnables
    nParams = sum(cellfun(@numel, net.Learnables.Value));

    % Find input size from ImageInputLayer
    inIdx = find(arrayfun(@(l) isa(l, 'nnet.cnn.layer.ImageInputLayer'), layers), 1);
    assert(~isempty(inIdx), 'Network must contain an ImageInputLayer.');
    inSize = layers(inIdx).InputSize; % [H W C]
    dlX = dlarray(zeros([inSize 1], 'single'), 'SSCB');

    % Query exact output shape of every layer in the graph
    allNames = arrayfun(@(l) l.Name, layers, 'UniformOutput', false);
    outs = cell(1, numel(allNames));
    [outs{:}] = forward(net, dlX, 'Outputs', allNames);

    shapeMap = containers.Map();
    for i = 1:numel(allNames)
        sz = size(outs{i});
        if numel(sz) < 3, sz(end+1:3) = 1; end
        shapeMap(allNames{i}) = sz(1:3); % [H W C]
    end

    macs = 0;
    elemFlops = 0;

    for i = 1:numel(layers)
        L = layers(i);
        outSz = shapeMap(L.Name);
        if isa(L, 'nnet.cnn.layer.Convolution2DLayer')
            inName = find_first_source(conns, L.Name);
            inSz = shapeMap(inName);
            kh = L.FilterSize(1);
            kw = L.FilterSize(2);
            cIn = inSz(3);
            cOut = outSz(3);
            nPos = outSz(1) * outSz(2);
            layerMacs = nPos * cOut * (kh * kw * cIn);
            macs = macs + layerMacs;
            elemFlops = elemFlops + nPos * cOut; % bias add
        elseif isa(L, 'nnet.cnn.layer.GlobalAveragePooling2DLayer')
            inName = find_first_source(conns, L.Name);
            inSz = shapeMap(inName);
            elemFlops = elemFlops + prod(inSz);
        elseif isa(L, 'nnet.cnn.layer.AdditionLayer') || isa(L, 'nnet.cnn.layer.MultiplicationLayer')
            elemFlops = elemFlops + prod(outSz) * max(1, L.NumInputs - 1);
        elseif isa(L, 'nnet.cnn.layer.LeakyReLULayer') || isa(L, 'nnet.cnn.layer.ReLULayer') || isa(L, 'nnet.cnn.layer.SigmoidLayer')
            elemFlops = elemFlops + prod(outSz);
        end
    end

    info.nParams          = nParams;
    info.fp32_kb          = (nParams * 4) / 1024;
    info.fp16_kb          = (nParams * 2) / 1024;
    info.macs             = macs;
    info.flops_2x_macs    = 2 * macs;
    info.total_flops      = 2 * macs + elemFlops;
    info.mflops           = info.flops_2x_macs / 1e6;
    info.gflops           = info.flops_2x_macs / 1e9;
    info.total_mflops     = info.total_flops / 1e6;
    info.input_size       = inSize;
end

function srcName = find_first_source(conns, destLayerName)
    srcName = '';
    for k = 1:height(conns)
        dst = conns.Destination{k};
        slashIdx = strfind(dst, '/');
        if ~isempty(slashIdx)
            dstLayer = dst(1:slashIdx(1)-1);
        else
            dstLayer = dst;
        end
        if strcmp(dstLayer, destLayerName)
            src = conns.Source{k};
            sIdx = strfind(src, '/');
            if ~isempty(sIdx)
                srcName = src(1:sIdx(1)-1);
            else
                srcName = src;
            end
            return;
        end
    end
end
