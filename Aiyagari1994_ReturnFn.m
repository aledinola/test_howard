function F=Aiyagari1994_ReturnFn(aprime,a,z,w,r,crra)
% The return function is essentially the combination of the utility
% function and the constraints.

c=w*z+(1+r)*a-aprime; 

F=-Inf;
if c>0
    if crra==1
        F=log(c);
    else
        F=(c^(1-crra) -1)/(1-crra);
    end
end

end %end function