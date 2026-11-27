package com.example.neuralnetwork.exception;

/**
 * Racine de la hierarchie d'exceptions du projet.
 *
 * <p>Toutes les exceptions metier heritent de cette classe afin que
 * l'appelant puisse attraper une seule famille si besoin.
 */
public class NeuralNetworkException extends RuntimeException {

    public NeuralNetworkException(String message) {
        super(message);
    }

    public NeuralNetworkException(String message, Throwable cause) {
        super(message, cause);
    }
}
