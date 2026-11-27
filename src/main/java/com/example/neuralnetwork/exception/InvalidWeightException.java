package com.example.neuralnetwork.exception;

/**
 * Levee lorsqu'un poids de connexion n'est pas un nombre reel compris dans [0, 1].
 */
public class InvalidWeightException extends NeuralNetworkException {

    public InvalidWeightException(String message) {
        super(message);
    }
}
