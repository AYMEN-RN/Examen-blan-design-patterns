package com.example.neuralnetwork.activation;

/**
 * Activation ReLU (Rectified Linear Unit) : {@code f(x) = max(0, x)}.
 *
 * <p>{@code f(x)=x} pour {@code x > 0}, {@code f(0)=0}, {@code f(x)=0} pour
 * {@code x < 0}. Sortie toujours {@code >= 0}.
 */
public final class ReLUActivation implements ActivationFunction {

    @Override
    public double apply(double x) {
        return Math.max(0.0, x);
    }
}
