function val = get_field_or(s, fieldName, defaultVal)
% GET_FIELD_OR Returns s.(fieldName) if present, otherwise defaultVal.
    if isfield(s, fieldName)
        val = s.(fieldName);
    else
        val = defaultVal;
    end
end
