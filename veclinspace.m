function x_vec = veclinspace(x_min,x_max,n)

step  = (x_max-x_min)/(n-1);
x_vec = x_min+(0:n-1)'.*step;

end