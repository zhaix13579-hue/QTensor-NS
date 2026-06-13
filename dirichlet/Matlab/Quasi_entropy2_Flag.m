function Label_PD = Quasi_entropy2_Flag(q, n)
    %QUASI_ENTROPY2_FLAG  Positive-definiteness admissibility test.
    % This optimized entry keeps the original 5N/8N ordering and replaces the
    % large sparse block-diagonal Cholesky test by the equivalent 3-by-3
    % Sylvester leading-principal-minor checks at every grid point.
    Label_PD = Quasi_entropy2_Flag_fast(q, n);
end
