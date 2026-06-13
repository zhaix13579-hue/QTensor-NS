function [J1, J2, K2] = spectral_grid(n, Length)
%SPECTRAL_GRID Fourier wave-number grid for the periodic square.
%
% The ordering matches the existing project-local spectral_grid helpers:
%   [0, 1, ..., n/2, -n/2+1, ..., -1] * 2*pi/Length.

    persistent cache_n cache_Length cache_J1 cache_J2 cache_K2

    if mod(n, 2) ~= 0
        error('spectral_grid assumes n is even.');
    end

    if isempty(cache_n) || cache_n ~= n || ~isequal(cache_Length, Length)
        K = [0:(n / 2), (-n / 2 + 1):-1]' * (2 * pi / Length);
        [cache_J1, cache_J2] = meshgrid(K, K);
        cache_K2 = cache_J1 .^ 2 + cache_J2 .^ 2;
        cache_n = n;
        cache_Length = Length;
    end

    J1 = cache_J1;
    J2 = cache_J2;
    K2 = cache_K2;
end
